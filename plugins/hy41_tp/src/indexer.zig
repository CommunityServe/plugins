//! Which tokens a row of an indexed layer reads: its own group of four up to itself, and the groups before it with the best scores, 2,048
//! tokens in all. A finished group is scored by one key pooled from its tokens' keys.
//!
//! The index rows in the cache, one a token: the token's own key, but at a group's last token the group's key. So the open group's token
//! keys are always there, also after rows are cut back, and the groups' keys lie four rows apart.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const kv = kit.bases.kv;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const Rows = facts.Rows;
const Token = facts.Token;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const pool = config.pool;

pub const Indexer = struct {
    query: Matrix,
    key: Matrix,
    heads: Matrix,
    pooling: fast.indexer.Weights,

    pub fn read(r: *const Reader, i: usize) !Indexer {
        const at = "model.layers.{d}.self_attn.compressed_indexer.";
        return .{
            .query = try r.matrix(at ++ "query_projection", .{i}),
            .key = try r.matrix(at ++ "token_key_projection", .{i}),
            .heads = try r.matrix(at ++ "head_weight_projection", .{i}),
            .pooling = .{
                .key_norm = try r.get(at ++ "token_key_norm.weight", .{i}),
                .value = try r.get(at ++ "key_value_projection.weight", .{i}),
                .gate = try r.get(at ++ "key_gate_projection.weight", .{i}),
                .place = try r.get(at ++ "intra_group_ape", .{i}),
                .group_norm = try r.get(at ++ "key_norm.weight", .{i}),
            },
        };
    }
};

/// Whether `n` rows from token `at` on finish a group that was open.
pub fn finishes(at: u32, n: u32) bool {
    return at % pool != 0 and at % pool + n >= pool;
}

/// For each layer, for each user, the first index rows `[before, width]` of the group that was open and that the user's rows finish; nothing
/// where they finish none. They are copies, for a forward to make before its first append: MLX writes a cache in place only once every read of
/// it has ended, and the append comes many layers later. The slice is the graph's allocator's.
/// `starts` gives the row boundaries, either planned or settled.
pub fn openRows(cfg: *const Config, c: *const Ctx, starts: []const u32) ![]A {
    const g = c.g;
    const users = starts.len - 1;
    const out = try g.a.alloc(A, cfg.num_hidden_layers * users);
    errdefer g.a.free(out);
    @memset(out, .{});
    var lg = g.scope();
    defer lg.deinit();
    const width: c_int = @intCast(cfg.index_head_dim);
    for (c.caches[0..users], c.positions, 0..) |cache, at, u| {
        const before: c_int = @intCast(at % pool);
        if (!finishes(at, starts[u + 1] - starts[u])) continue;
        for (0..cfg.num_hidden_layers) |i| if (cfg.indexed(i)) {
            var view = try kv.view(c, cache, @intCast(cfg.keeper(i)));
            defer kv.release(c, &view);
            const held: A = .{ .ctx = view.v.ctx };
            const sh = shape(held);
            const last = try lg.reshape(try lg.slice(held, &.{ 0, 0, sh[2] - before, sh[3] - width }, sh), &.{ before, width });
            out[i * users + u] = try g.keep(try lg.contiguous(last));
        };
    }
    return out;
}

/// The index rows `[rows, width]` from `key`'s product `raw` of the layer input; `open` is this layer's part of `openRows`. The launch waits for
/// `behind`. Those of `abreast` and the launches run side by side, and each is there once all are.
pub fn indexRows(cfg: *const Config, m: *const Indexer, c: *const Ctx, rows: *const Rows, open: []const A, raw: A, behind: ?A, abreast: []A) !A {
    const g = c.g;
    // A row's place counts from the first token of the group its user's rows begin in.
    const tokens = try rows.seated(g);
    defer g.a.free(tokens);
    for (tokens, rows.tokens) |*t, whose| t.at -= c.positions[whose.user] / pool * pool;
    const out = try g.a.alloc(A, rows.parts());
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const p = rows.part(i);
        const own, const opened, const some, const angles = .{ try p.of(g, raw), open[p.first..p.last], tokens[p.from..p.to], try p.of(g, rows.group) };
        o.* = try fast.indexer.rows(g, &m.pooling, own, opened, some, angles, cfg.rms_norm_eps, behind) orelse plain: {
            declined.note(.index_rows, fast.indexer.rowsRefusal(g.s, &m.pooling, own, opened, some, angles));
            const each = try g.a.alloc(A, opened.len);
            defer g.a.free(each);
            for (each, opened, p.first..) |*e, before, u| e.* = try pooled(g, &m.pooling, try rows.of(g, raw, u), before, try rows.of(g, rows.group, u), cfg.rms_norm_eps);
            break :plain try g.concat(each, 0);
        };
    }
    if (abreast.len > 0) {
        const all = try std.mem.concat(g.a, A, &.{ abreast, out });
        defer g.a.free(all);
        try facts.together(g, all, &.{});
        @memcpy(abreast, all[0..abreast.len]);
        @memcpy(out, all[abreast.len..]);
    }
    return g.concat(out, 0);
}

/// One user's index rows from the raw keys `x`; `open` is the group before them, or nothing where they do not finish it.
fn pooled(g: *Graph, w: *const fast.indexer.Weights, x: A, open: A, angles: A, eps: f32) !A {
    var own = try g.astype(try g.rmsNorm(x, w.key_norm, eps), dtype(x));
    const before = if (open.ctx != null) shape(open)[0] else 0;
    if (before > 0) own = try g.concat(&.{ open, own }, 0);
    const all = shape(own)[0];
    const width = shape(own)[1];
    const groups = @divFloor(all, pool);
    if (groups == 0) return own;
    const tokens = try g.reshape(try g.sliceAxis(own, 0, 0, groups * pool), &.{ groups, pool, width });
    const wide = try g.astype(tokens, .float32);
    const share = try g.softmax(try g.add(try g.matmul(wide, try g.transpose(w.gate, &.{ 1, 0 })), w.place), 1, true);
    const sum = try g.sum(try g.mul(try g.matmul(wide, try g.transpose(w.value, &.{ 1, 0 })), share), 1, false);
    const last = try g.call(mlx.mlx_slice, .{ angles, &[_]c_int{ pool - 1 - before, 0 }, 2, shape(angles).ptr, 2, &[_]c_int{ pool, 1 }, 2 });
    const key = try facts.turned(g, try g.astype(try g.rmsNorm(sum, w.group_norm, eps), dtype(x)), last);
    const done = try g.concat(&.{ try g.sliceAxis(tokens, 1, 0, pool - 1), try g.expandDims(key, 1) }, 1);
    const joined = try g.concat(&.{ try g.reshape(done, &.{ groups * pool, width }), try g.sliceAxis(own, 0, groups * pool, all) }, 0);
    return g.sliceAxis(joined, 0, before, all);
}

/// From so many scores on, a round's rows times the groups before them, each rank of a pair makes half of the rows' picks; below, both make all, as
/// the twelve exchanges would take more than half of what is saved (0.24 of 1.26 ms at 1.07 million, calculated from a recording).
pub const least_scores = 300_000;
/// Only a test changes it.
pub var round_least: usize = least_scores;
/// Layers whose picks crossed the link in a round, and in a prompt pass or a half of one.
pub var round_shares: usize = 0;
pub var prompt_shares: usize = 0;

/// Whether the ranks share the picks of `rows`. Both ranks decide from the
/// tokens' places and the number of users. A pass of up to eight rows for one request stays local.
pub fn sharesRound(rows: *const Rows) bool {
    if (rows.users < 2 and rows.tokens.len <= 8) return false;
    var scores: usize = 0;
    for (rows.tokens) |t| scores += t.at / pool;
    return scores >= round_least;
}

/// What `picks` gives. With `own`, this rank's, both ranks' are on the link until `landed`.
pub const Picks = struct {
    ids: A,
    own: ?A = null,
    rows: usize,

    /// The GPU waits for the other rank's only behind `first`.
    pub fn landed(p: *const Picks, g: *Graph, first: []const A) !A {
        const own = p.own orelse return p.ids;
        return unpad(g, try facts.landedBehind(g, p.ids, own, if (first.len > 0) first else &.{own}), p.rows);
    }
};

/// The products that the picks' scores read: of the normed query latents `q_low` and of the layer input `x`.
pub const Asked = struct {
    q: A,
    share: A,

    pub fn of(m: *const Indexer, g: *Graph, x: A, q_low: A) !Asked {
        return .{ .q = try m.query.times(g, q_low), .share = try m.heads.times(g, x) };
    }
};

/// The groups each row reads beside its own, i32 `[rows, best]`, ascending, -1 behind them where it has fewer; null while no row has more than
/// it may read. `caches` hold the users' index rows. `behind`: of one user, whose cache is read behind the two products, so that its append
/// runs beside them (`attention.Long`).
/// For one part of a long prompt, and for a round of long chats, `split` gives the pair that will pick its rows and exchange the IDs.
pub fn picks(cfg: *const Config, g: *Graph, rows: *const Rows, caches: []const A, asked: *const Asked, behind: bool, split: ?weights.Tp) !Picks {
    const best = cfg.index_topk / pool - 1;
    std.debug.assert(picking(cfg, rows));
    const q, const share = .{ asked.q, asked.share };
    const tied = [1]A{if (behind) try facts.after(g, caches[0], &.{ q, share }) else .{}};
    const index = if (behind) &tied else caches;
    if (split) |tp| {
        std.debug.assert(tp.world_size == 2 and rows.tokens.len >= 2);
        const part = try owned(g, q, share, index, rows.tokens, rows.indexed, best, tp.rank);
        if (rows.users > 1) round_shares += 1 else prompt_shares += 1;
        // This exchange is required on both ranks, even when the local kernel declined.
        // The attention sum depends on the returned IDs. No separate wait on the host.
        return .{ .ids = try weights.exchanged(g, tp, part), .own = part, .rows = rows.tokens.len };
    }
    const tokens = try rows.seated(g);
    defer g.a.free(tokens);
    const out = try g.a.alloc(A, rows.parts());
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const p = rows.part(i);
        o.* = try together(g, try p.of(g, q), try p.of(g, share), index[p.first..p.last], tokens[p.from..p.to], try p.of(g, rows.indexed), best);
    }
    return .{ .ids = try g.concat(out, 0), .rows = rows.tokens.len };
}

/// The picks of the rows `tokens` of at most as many users as a launch reads. `index` holds those users' caches, and a token names its own there.
fn together(g: *Graph, q: A, share: A, index: []const A, tokens: []const Token, angles: A, best: usize) !A {
    if (!fast.indexer.needed(tokens, best)) return every(g, tokens, best);
    if (best == fast.indexer.best) {
        if (try fast.indexer.picks(g, q, share, index, tokens, angles)) |y| return y;
        declined.note(.picks, fast.indexer.picksRefusal(g.s, q, share, index, tokens, angles));
    }
    var each: [at_once]A = undefined;
    var n: usize = 0;
    var from: usize = 0;
    while (from < tokens.len) : (n += 1) {
        const to = from + ofOne(tokens[from..], 1);
        const a, const b = .{ @as(c_int, @intCast(from)), @as(c_int, @intCast(to)) };
        each[n] = try chosen(g, try g.sliceAxis(q, 0, a, b), try g.sliceAxis(share, 0, a, b), index[tokens[from].user], tokens[from..to], try g.sliceAxis(angles, 0, a, b), best);
        from = to;
    }
    return g.concat(each[0..n], 0);
}

/// Users a launch reads at most.
const at_once = fast.attn.max_users;

/// How many of `tokens` in front are of the first `users` users among them.
fn ofOne(tokens: []const Token, users: usize) usize {
    var n: usize = 1;
    while (n < tokens.len and tokens[n].user < tokens[0].user + users) n += 1;
    return n;
}

/// One contiguous part of the rows of a prompt or of a round. Keep the projections at their original
/// widths and every query's absolute position, including on the second rank.
fn owned(g: *Graph, q: A, share: A, index: []const A, tokens: []const Token, angles: A, best: usize, rank: usize) !A {
    const n = tokens.len;
    const cut = (n + 1) / 2;
    const from = if (rank == 0) 0 else cut;
    const to = if (rank == 0) cut else n;
    // The middle may lie within a user's rows, so a part can be of one user more than a launch reads.
    var out: [3]A = undefined;
    var sets: usize = 0;
    var at = from;
    while (at < to) : (sets += 1) {
        const end = at + ofOne(tokens[at..to], at_once);
        const first = tokens[at].user;
        const some = try g.a.dupe(Token, tokens[at..end]);
        defer g.a.free(some);
        for (some) |*t| t.user -= first;
        const a, const b = .{ @as(c_int, @intCast(at)), @as(c_int, @intCast(end)) };
        out[sets] = try together(g, try g.sliceAxis(q, 0, a, b), try g.sliceAxis(share, 0, a, b), index[first .. tokens[end - 1].user + 1], some, try g.sliceAxis(angles, 0, a, b), best);
        at = end;
    }
    const ids = try g.concat(out[0..sets], 0);
    // Both messages need the same size. Only an odd width needs one trailing row.
    if (to - from == cut) return ids;
    return g.concat(&.{ ids, try g.sliceAxis(ids, 0, 0, 1) }, 0);
}

fn unpad(g: *Graph, both: A, n: usize) !A {
    if (n % 2 == 0) return both;
    return g.sliceAxis(both, 0, 0, @intCast(n));
}

/// Whether `picks` makes any for `rows`.
pub fn picking(cfg: *const Config, rows: *const Rows) bool {
    return fast.indexer.needed(rows.tokens, cfg.index_topk / pool - 1);
}

/// The picks of `tokens` that may read every group before their own.
fn every(g: *Graph, tokens: []const Token, best: usize) !A {
    const out = try g.a.alloc(i32, tokens.len * best);
    defer g.a.free(out);
    for (tokens, 0..) |t, i| for (out[i * best ..][0..best], 0..) |*o, k| {
        o.* = if (k < t.at / pool) @intCast(k) else -1;
    };
    return g.fromSlice(i32, out, &.{ @intCast(tokens.len), @intCast(best) });
}

/// One user's picks.
fn chosen(g: *Graph, q: A, share: A, held: A, tokens: []const Token, angles: A, most: usize) !A {
    if (!fast.indexer.needed(tokens, most)) return every(g, tokens, most);
    const n: c_int = @intCast(tokens.len);
    const best: c_int = @intCast(most);
    const groups: c_int = @intCast(tokens[tokens.len - 1].at / pool);
    const width = shape(held)[3];
    const heads = shape(share)[1];
    const keys = try g.reshape(try g.call(mlx.mlx_slice, .{ held, &[_]c_int{ 0, 0, pool - 1, 0 }, 4, &[_]c_int{ 1, 1, groups * pool, width }, 4, &[_]c_int{ 1, 1, pool, 1 }, 4 }), &.{ groups, width });
    const wide = try facts.turned(g, try g.astype(try g.transpose(try g.reshape(q, &.{ n, heads, width }), &.{ 1, 0, 2 }), .float32), angles);
    const dots = try g.matmul(wide, try g.transpose(try g.astype(keys, .float32), &.{ 1, 0 }));
    const near = try g.mul(try g.maximum(dots, try g.scalar(0, .float32)), try g.expandDims(try g.transpose(share, &.{ 1, 0 }), 2));
    // The heads' common factor does not change the order, so it is left out.
    const scores = try g.sum(near, 0, false);

    const own = try g.a.alloc(i32, tokens.len);
    defer g.a.free(own);
    for (own, tokens) |*o, t| o.* = @intCast(t.at / pool);
    const all = try g.arange(0, @floatFromInt(groups), 1, .int32);
    const never = try g.scalar(std.math.inf(f32), .float32);
    const cost = try g.where(try g.less(all, try g.fromSlice(i32, own, &.{ n, 1 })), try g.neg(scores), never);
    const top = try g.astype(try g.sliceAxis(try g.argpartition(cost, best - 1, 1), 1, 0, best), .int32);
    // Those of later groups sort behind all others.
    const last = try g.fromSlice(i32, &.{groups}, &.{1});
    const sorted = try g.call(mlx.mlx_sort_axis, .{ try g.where(try g.less(try g.takeAlong(cost, top, 1), never), top, last), 1 });
    return g.where(try g.less(sorted, last), sorted, try g.fromSlice(i32, &.{-1}, &.{1}));
}

test "hy41_tp prompt picks: one request needs nine rows and 300,000 scores" {
    var tokens: [9]Token = undefined;
    var rows: Rows = .{ .users = 1, .tokens = &tokens, .starts = &.{ 0, 9 }, .indexed = .{}, .group = .{}, .window = .{} };
    // Nine rows starting at 133,330 give 299,998 scores. One token later they give 300,000.
    for (&tokens, 0..) |*token, i| token.* = .{ .user = 0, .at = @intCast(133_330 + i) };
    try std.testing.expect(!sharesRound(&rows));
    for (&tokens) |*token| token.at += 1;
    try std.testing.expect(sharesRound(&rows));
    rows.tokens = tokens[0..8];
    rows.starts = &.{ 0, 8 };
    for (&tokens) |*token| token.at += 100_000;
    try std.testing.expect(!sharesRound(&rows));
}

test "hy41_tp index share: every portable pick including tied scores and short rows" {
    const tk = @import("fast/testkit.zig");
    const t = std.testing;
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var host = tk.Host.init(109);
    defer host.deinit();
    const n = 33;
    const best = 7;
    var tokens: [n]Token = undefined;
    for (&tokens, 0..) |*v, i| v.* = .{ .user = 0, .at = @intCast(12 + i) };
    const q = try tk.bf16Array(&g, try host.normal(n * 16 * 128, 1), &.{ n, 2048 });
    const keys = try tk.bf16Array(&g, try host.normal(48 * 128, 1), &.{ 1, 1, 48, 128 });
    const angles = try g.fromSlice(f32, try host.angles(n), &.{ n, 64 });
    for ([_]f32{ 0, 1 }) |scale| {
        const heads = try tk.bf16Array(&g, try host.normal(n * 16, scale), &.{ n, 16 });
        const want = try chosen(&g, q, heads, keys, &tokens, angles, best);
        try expectOwned(&g, q, heads, &.{keys}, &tokens, angles, best, want);
    }
}

/// The rows of a round: `each[u]` of user `u`, whose texts are `least` tokens long and `more` longer from one user to the next.
fn roundOf(tokens: []Token, each: []const u32, least: u32, more: u32) void {
    var n: usize = 0;
    for (each, 0..) |count, u| for (0..count) |i| {
        tokens[n] = .{ .user = @intCast(u), .at = least + more * @as(u32, @intCast(u)) + @as(u32, @intCast(i)) };
        n += 1;
    };
    std.debug.assert(n == tokens.len);
}

test "hy41_tp index share: a round of more users than a launch reads, cut within a user's rows, some with nothing to pick" {
    const tk = @import("fast/testkit.zig");
    const t = std.testing;
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var host = tk.Host.init(110);
    defer host.deinit();
    const best = 7;
    // The middle lies in the last user's rows, in the first one's, and between two users.
    inline for (.{ @as([19]u32, @splat(1)) ++ [_]u32{ 9, 14 }, [_]u32{33} ++ @as([20]u32, @splat(1)), [_]u32{ 3, 3 }, [_]u32{ 1, 1 } }) |each| {
        const n = comptime blk: {
            var sum: usize = 0;
            for (each) |v| sum += v;
            break :blk sum;
        };
        var tokens: [n]Token = undefined;
        roundOf(&tokens, &each, 20, 5);
        var keys: [each.len]A = undefined;
        for (&keys, 0..) |*k, u| {
            const long = (20 + 5 * u + each[u] + 3) / 4 * 4;
            k.* = try tk.bf16Array(&g, try host.normal(long * 128, 1), &.{ 1, 1, @intCast(long), 128 });
        }
        const q = try tk.bf16Array(&g, try host.normal(n * 16 * 128, 1), &.{ n, 2048 });
        const heads = try tk.bf16Array(&g, try host.normal(n * 16, 1), &.{ n, 16 });
        const angles = try g.fromSlice(f32, try host.angles(n), &.{ n, 64 });
        var own: [each.len]A = undefined;
        var from: usize = 0;
        for (&own, keys, each) |*o, k, count| {
            const a, const b = .{ @as(c_int, @intCast(from)), @as(c_int, @intCast(from + count)) };
            o.* = try chosen(&g, try g.sliceAxis(q, 0, a, b), try g.sliceAxis(heads, 0, a, b), k, tokens[from..][0..count], try g.sliceAxis(angles, 0, a, b), best);
            from += count;
        }
        try expectOwned(&g, q, heads, &keys, &tokens, angles, best, try g.concat(&own, 0));
    }
}

test "hy41_tp gpu index share: both ranks' picks of a round of long chats are those of today's launches" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer root.deinit();
    var host = tk.Host.init(111);
    defer host.deinit();
    const most = at_once;
    for ([_]struct { users: usize, least: u32, more: u32 }{ .{ .users = 2, .least = 9000, .more = 21000 }, .{ .users = 7, .least = 1500, .more = 3001 }, .{ .users = 29, .least = 1900, .more = 1207 } }) |case| {
        var g = root.scope();
        defer g.deinit();
        const each = try host.alloc(u32, case.users);
        var n: usize = 0;
        for (each, 0..) |*v, u| {
            v.* = @intCast(1 + (u * 5 + 3) % 8);
            n += v.*;
        }
        const tokens = try host.alloc(Token, n);
        roundOf(tokens, each, case.least, case.more);
        const keys = try host.alloc(A, case.users);
        for (keys, 0..) |*k, u| k.* = try timing.normal(&g, &.{ 1, 1, @intCast((case.least + case.more * u + 11) / 4 * 4), 128 }, .bfloat16, 1);
        const rows: c_int = @intCast(n);
        const q = try timing.normal(&g, &.{ rows, 2048 }, .bfloat16, 1);
        const heads = try timing.normal(&g, &.{ rows, 16 }, .bfloat16, 1);
        const angles = try g.fromSlice(f32, try host.angles(n), &.{ rows, 64 });
        // As `picks` makes them without a pair: a launch for each 16 users.
        var parts: [2]A = undefined;
        var sets: usize = 0;
        var from: usize = 0;
        while (from < n) : (sets += 1) {
            const to = from + ofOne(tokens[from..], most);
            const first = tokens[from].user;
            const some = try host.alloc(Token, to - from);
            for (some, tokens[from..to]) |*o, v| o.* = .{ .user = v.user - first, .at = v.at };
            const a, const b = .{ @as(c_int, @intCast(from)), @as(c_int, @intCast(to)) };
            parts[sets] = (try fast.indexer.picks(&g, try g.sliceAxis(q, 0, a, b), try g.sliceAxis(heads, 0, a, b), keys[first .. tokens[to - 1].user + 1], some, try g.sliceAxis(angles, 0, a, b))) orelse return error.Declined;
            from = to;
        }
        try expectOwned(&g, q, heads, keys, tokens, angles, fast.indexer.best, try g.concat(parts[0..sets], 0));
    }
}

test "hy41_tp gpu index share: every wide pick with both ranks and uneven tiles" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer root.deinit();
    var host = tk.Host.init(109);
    defer host.deinit();
    for ([_][2]u32{ .{ 32768, 768 }, .{ 45000, 1024 }, .{ 45003, 1021 }, .{ 46024, 1027 }, .{ 100000, 960 } }) |case| {
        var g = root.scope();
        defer g.deinit();
        const pos = case[0];
        const n: c_int = @intCast(case[1]);
        const tokens = try host.alloc(Token, case[1]);
        for (tokens, 0..) |*v, i| v.* = .{ .user = 0, .at = pos + @as(u32, @intCast(i)) };
        const q = try timing.normal(&g, &.{ n, 2048 }, .bfloat16, 1);
        const keys = try timing.normal(&g, &.{ 1, 1, @intCast(pos + case[1]), 128 }, .bfloat16, 1);
        const angles = try g.fromSlice(f32, try host.angles(case[1]), &.{ n, 64 });
        const heads = try timing.normal(&g, &.{ n, 16 }, .bfloat16, 1);
        const want = (try fast.indexer.picks(&g, q, heads, &.{keys}, tokens, angles)) orelse return error.Declined;
        try expectOwned(&g, q, heads, &.{keys}, tokens, angles, fast.indexer.best, want);
    }
}

fn expectOwned(g: *Graph, q: A, heads: A, keys: []const A, tokens: []const Token, angles: A, best: usize, want: A) !void {
    const a = try owned(g, q, heads, keys, tokens, angles, best, 0);
    const b = try owned(g, q, heads, keys, tokens, angles, best, 1);
    try std.testing.expectEqualSlices(c_int, shape(a), shape(b));
    const got = try unpad(g, try g.concat(&.{ a, b }, 0), tokens.len);
    try kit.mlx_ops.evalMany(&.{ want, got });
    const count = tokens.len * best;
    try std.testing.expectEqualSlices(c_int, shape(want), shape(got));
    try std.testing.expectEqualSlices(i32, mlx.mlx_array_data_int32(want).?[0..count], mlx.mlx_array_data_int32(got).?[0..count]);
}
