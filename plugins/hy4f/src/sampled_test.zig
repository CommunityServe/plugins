//! A sampled request's drafted rounds (`NativeDrafter.verify` + `finish`, the engine accepting) are exact in
//! distribution: on the drafter proof pack (TF32 off), after the proof prompt and a fixed first token `t1`, the joint
//! distribution of the next two tokens `(x2, x3)` from drafted rounds equals plain sampling's, at temperature 1, at the
//! card's settings (temperature 0.9, top_p 1.0) and at temperature 0.9 with top_p 0.95.
//!
//! The accept is the engine's, reproduced here from its source (the kit exports no accept code; line numbers at the
//! release server, mlx-serve 3ad7a395d): src/engines/mlx/spec/dspark.zig:738 `stochasticVerdict` (non-keyed arm, no
//! drafter law: `nativeSampledRound`, dspark.zig:222) over
//! src/engines/mlx/sampling/spec_sampling.zig:32-80 `probsAllPositions` and
//! src/engines/mlx/spec/mtp/batched_graph.zig:56-140 `mtpBatchedAcceptGraph` (one-hot proposal): every verify row's
//! filtered target probs (temperature, then top-p over ranks: a rank stays while the mass strictly above it is under
//! top_p, src/engines/mlx/sampling/filters.zig:275-322, then softmax); draft k kept while u < min(1, p_k(draft k)), u
//! uniform; at the first reject the next token drawn from normalize(max(p_a - onehot(draft a), 0)), on a full accept
//! from the bonus row. The second token, after a reject at the first draft, comes from the next round, which verifies
//! from the state `finish(0)` left.
//!
//! The verify's logits are deterministic for a state, so each state is verified once on the GPU and the trials draw on
//! the host: round 1 from the prompt's state; round 2 from the state `finish(0)` leaves, once for every token `a` it
//! can start from. The oracle is the plain path's exact distribution in float64 from the model's own 1-row decode
//! logits: P(a, b) = p(a | prompt, t1) p(b | prompt, t1, a), every `a` forwarded. Two arms: the drafter's own drafts
//! through the plugin's `NativeDrafter.verify` and `finish` (the hooks the engine calls), and planted drafts that are the
//! plain path's argmax (a high-acceptance arm, `round_mod.verify` with the plant). Each arm draws 500,000 trials; the test
//! is Pearson's chi-square, over the joint's cells (cells expected under 5 pooled) and over the joint of the two tokens'
//! rank buckets under the oracle (ranks 0-6 and the rest), each against its 1 - 1e-6 quantile (Wilson-Hilferty);
//! the draws the oracle gives probability 0 join the pooled cell (and are printed). Two red checks fail the same test:
//! a planted biased accept (a draft kept whenever it is among the row's top 2) on the planted arm, and a planted defect
//! in the plugin's verify (`Plant.shift_logits`: each row handed the next row's logits) under the engine's true accept.
//! A seeded request repeats: the hooks' verify from the same state twice gives the same drafts and the same logits,
//! bit for bit (the engine's keyed draws then give the same tokens).
//! Beside it, `finish` settles as `step` does: verify + finish(a) with planted drafts leaves the state a greedy round
//! with the same drafts leaves (the next round and decode step bit for bit).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const dg = @import("dfly_gpu_tests.zig");
const round_mod = @import("round.zig");
const plugin = @import("../plugin.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

const trials = 500_000;
/// The standard normal's 1 - 1e-6 quantile.
const z_alarm = 4.7534;

const Setting = struct { name: []const u8, temperature: f64, top_p: f64 };
const settings = [_]Setting{
    .{ .name = "T 1", .temperature = 1.0, .top_p = 1.0 },
    .{ .name = "card (T 0.9, top_p 1.0)", .temperature = 0.9, .top_p = 1.0 },
    .{ .name = "T 0.9, top_p 0.95", .temperature = 0.9, .top_p = 0.95 },
};

fn ref(x: mlx.mlx_array) mlx.mlx_array {
    var r = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&r, x);
    return r;
}

/// A second handle on every layer's K, V and states of `src` (a forward on either grows its own).
fn clone(src: *const gt.Dense) gt.Dense {
    var c: gt.Dense = .{};
    for (&c.k, &c.v, &c.conv, &c.ssm, src.k, src.v, src.conv, src.ssm) |*k, *v, *cv, *sm, sk, sv, scv, ssm| {
        if (sk.ctx != null) k.* = ref(sk);
        if (sv.ctx != null) v.* = ref(sv);
        if (scv.ctx != null) cv.* = ref(scv);
        if (ssm.ctx != null) sm.* = ref(ssm);
    }
    return c;
}

fn host(a: std.mem.Allocator, x: mlx.mlx_array) ![]f32 {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const y = try g.contiguous(try g.astype(.{ .ctx = x.ctx }, .float32));
    try ops.eval(y);
    const d = mlx.mlx_array_data_float32(y) orelse return error.NoData;
    return a.dupe(f32, d[0..mlx.mlx_array_size(y)]);
}

fn argmaxRow(r: []const f32) u32 {
    var b: usize = 0;
    for (r, 0..) |x, i| if (x > r[b]) {
        b = i;
    };
    return @intCast(b);
}

/// Slot `slot`'s forward of `tokens` at `pos` on `cache`: the last row's logits on the host (in `a`).
fn forwardLast(p: *dg.Proof, a: std.mem.Allocator, cache: *gt.Dense, tokens: []const u32, pos: u32, slot: u32) ![]f32 {
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const ids = [_]u32{slot};
    const f: abi.Forward = .{ .mode = if (tokens.len > 1) .prefill else .decode, .logits = .last_row, .rows = @intCast(tokens.len), .tokens = .of(tokens), .positions = .of(&positions), .caches = .of(&handles), .slots = .of(&ids), .cache_ops = &gt.DenseOps.table };
    var out: abi.ForwardOut = .{};
    if (!plugin.table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
    const lg: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(lg);
    return host(a, lg);
}

/// A round's forward for slot `slot` from `t1` at `pos` on `cache`, on a host that settles.
fn roundForward(t1: *const [1]u32, pos: *const [1]u32, handles: *const [1]abi.Handle, ids: *const [1]u32) abi.Forward {
    return .{ .mode = .verify, .rows = 1, .tokens = .of(t1), .positions = .of(pos), .caches = .of(handles), .slots = .of(ids), .cache_ops = &gt.DenseOps.table, .accept_cap = 16, .settles_round = true };
}

/// One verify (the sampled hook's own: `round_mod.verify`, `plant` drafts or the drafter's) of slot `slot` from `t1` at
/// `pos` on `cache`, then `finish(accepted)` and the host's settle: the verified ids and rows' logits (in `a`).
const Verify = struct { ids: [config.max_dfly_block]u32, rows: u32, logits: []f32 };

/// `hooks`: through the plugin's `NativeDrafter.verify` and `finish` (the engine's calls; no plant there).
fn verifyFinish(p: *dg.Proof, a: std.mem.Allocator, cache: *gt.Dense, slot: u32, t1: u32, pos: u32, plant: round_mod.Plant, accepted: u32, hooks: bool) !Verify {
    const t = [_]u32{t1};
    const ps = [_]u32{pos};
    const handles = [_]abi.Handle{cache};
    const ids = [_]u32{slot};
    const f = roundForward(&t, &ps, &handles, &ids);
    var out: abi.ForwardOut = .{};
    const nd = plugin.native_drafter;
    if (hooks) {
        if (!nd.verify.?(p.model, &f, &out).isOk()) return error.VerifyRefused;
    } else try round_mod.verify(p.ld(), &f, plant, &out);
    try testing.expect(out.draft_probs.ctx == null); // point-mass drafts: the engine's one-hot accept
    const lg_arr: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(lg_arr);
    var res: Verify = .{ .ids = undefined, .rows = out.round.n, .logits = try host(a, lg_arr) };
    @memcpy(res.ids[0..res.rows], out.round.tokens[0..res.rows]);
    var fo: abi.ForwardOut = .{};
    if (hooks) {
        if (!nd.finish.?(p.model, accepted, &fo).isOk()) return error.FinishRefused;
    } else try round_mod.finish(p.ld(), accepted, &fo);
    try testing.expect(!p.ld().pending.open);
    try testing.expectEqual(@as(u64, pos + 1 + accepted), fo.round.position);
    try cache.truncate(@intCast(fo.round.position), .{ .ctx = mlx.gpuStream().ctx });
    return res;
}

/// Slot `slot`'s source row set to `t`'s (references of its own). This line keeps 4 source rows a load
/// (`dfly.Dfly.tails`): the proofs use slots 1 to 4 only, so none is evicted.
fn seedTail(p: *dg.Proof, slot: u32, t: *const @import("dfly.zig").Tail) !void {
    const d = p.ld().dfly.?;
    var sel: [config.max_dfly_layers]ops.Array = undefined;
    for (&sel, t.sel[0..sel.len]) |*o, x| o.* = .{ .ctx = x.ctx };
    d.setTail(slot, t.at, .{ .ctx = t.hidden.ctx }, sel[0..d.cfg.layers]);
}

fn tailOf(p: *dg.Proof, slot: u32) !*@import("dfly.zig").Tail {
    return p.ld().dfly.?.findTail(slot) orelse error.NoRecord;
}

test "hy4f gpu: sampled DFly2.1 settles zero, partial and full acceptance through the native hooks" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try dg.Proof.initDfly21();
    defer p.deinit();
    const a = p.arena.allocator();
    const prompt = reference.proof_tokens;
    var prefix: gt.Dense = .{};
    defer prefix.deinit();
    const p0: u32 = prompt.len;
    const anchor = argmaxRow(try forwardLast(p, a, &prefix, &prompt, 0, 1));
    const seed = try tailOf(p, 1);
    for ([_]u32{ 0, 3, config.dfly21_drafts }) |accepted| {
        var verified = clone(&prefix);
        defer verified.deinit();
        var plain = clone(&prefix);
        defer plain.deinit();
        try seedTail(p, 2, seed);
        const result = try verifyFinish(p, a, &verified, 2, anchor, p0, .{}, accepted, true);
        try testing.expectEqual(@as(u32, config.max_dfly_block), result.rows);
        const next = p0 + 1 + accepted;
        try testing.expectEqual(next, (try tailOf(p, 2)).at);
        const kept = result.ids[0 .. 1 + accepted];
        _ = try forwardLast(p, a, &plain, kept, p0, 3);
        const probe = [_]u32{anchor};
        const after_verify = try forwardLast(p, a, &verified, &probe, next, 2);
        const after_plain = try forwardLast(p, a, &plain, &probe, next, 3);
        var gap: f32 = 0;
        for (after_verify, after_plain) |u, v| gap = @max(gap, @abs(u - v));
        try testing.expect(gap <= reference.tol);
    }
}

// ── the host side: the filter, the engine's accept, the test ──

/// The request's filtered target probs of `logits` (`probsAllPositions` in float64: temperature, top-p, softmax).
fn filtered(a: std.mem.Allocator, logits: []const f32, s: Setting) ![]f64 {
    const v = logits.len;
    const p = try a.alloc(f64, v);
    var mx: f64 = -std.math.inf(f64);
    for (logits, p) |x, *o| {
        o.* = @as(f64, x) / s.temperature;
        mx = @max(mx, o.*);
    }
    var sum: f64 = 0;
    for (p) |*o| {
        o.* = @exp(o.* - mx);
        sum += o.*;
    }
    for (p) |*o| o.* /= sum;
    if (s.top_p < 1.0) {
        const idx = try a.alloc(u32, v);
        for (idx, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, idx, @as([]const f64, p), struct {
            fn lt(q: []const f64, x: u32, y: u32) bool {
                return q[x] > q[y] or (q[x] == q[y] and x < y);
            }
        }.lt);
        var above: f64 = 0;
        var kept: f64 = 0;
        const keep = try a.alloc(bool, v);
        for (idx) |i| {
            keep[i] = above < s.top_p;
            above += p[i];
            if (keep[i]) kept += p[i];
        }
        for (p, keep) |*o, k| o.* = if (k) o.* / kept else 0;
    }
    return p;
}

/// Every index's rank bucket in `p`: its rank (0 = the most probable; ties by index), the ranks from `buckets - 1` on one.
fn rankBuckets(a: std.mem.Allocator, p: []const f64) ![]u8 {
    const idx = try a.alloc(u32, p.len);
    for (idx, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, idx, p, struct {
        fn lt(q: []const f64, x: u32, y: u32) bool {
            return q[x] > q[y] or (q[x] == q[y] and x < y);
        }
    }.lt);
    const out = try a.alloc(u8, p.len);
    for (idx, 0..) |i, r| out[i] = @intCast(@min(r, buckets - 1));
    return out;
}

/// A row's draws: the distribution itself, or the residual after a draft `d` (max(p - onehot(d), 0), normalized).
const Draw = struct {
    cdf: []f64,

    fn of(a: std.mem.Allocator, p: []const f64, d: ?u32) !Draw {
        const cdf = try a.alloc(f64, p.len);
        var s: f64 = 0;
        for (p, 0..) |x, i| {
            s += if (d != null and d.? == i) @max(x - 1.0, 0) else x;
            cdf[i] = s;
        }
        return .{ .cdf = cdf };
    }

    fn sample(dr: Draw, rng: std.Random) u32 {
        const u = rng.float(f64) * dr.cdf[dr.cdf.len - 1];
        var lo: usize = 0;
        var hi: usize = dr.cdf.len - 1;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (dr.cdf[mid] > u) hi = mid else lo = mid + 1;
        }
        return @intCast(lo);
    }
};

/// A verified row: its filtered probs, its draft (null: the bonus row), the residual's draws.
const Row = struct {
    p: []f64,
    d: ?u32,
    corr: Draw,
    top2: [2]u32,

    fn of(a: std.mem.Allocator, logits: []const f32, d: ?u32, s: Setting) !Row {
        const p = try filtered(a, logits, s);
        var t0: u32 = 0;
        for (p, 0..) |x, i| if (x > p[t0]) {
            t0 = @intCast(i);
        };
        var t1: u32 = if (t0 == 0) 1 else 0;
        for (p, 0..) |x, i| if (i != t0 and x > p[t1]) {
            t1 = @intCast(i);
        };
        return .{ .p = p, .d = d, .corr = try Draw.of(a, p, d), .top2 = .{ t0, t1 } };
    }

    /// The engine's accept of the row's draft (`biased`: the red check's, a draft in the row's top 2 always kept).
    fn keeps(r: *const Row, rng: std.Random, biased: bool) bool {
        const d = r.d orelse return false;
        if (biased and (d == r.top2[0] or d == r.top2[1])) return true;
        return rng.float(f64) < @min(1.0, r.p[d]);
    }
};

/// One trial's two tokens under the engine's rule: round 1's rows `r1` (row 0 draft d1, row 1 draft d2 or the bonus),
/// round 2's first row for each start `a` (`r2[a]`).
fn trial(r1: []const Row, r2: []const Row, rng: std.Random, biased: bool) [2]u32 {
    if (r1[0].keeps(rng, biased)) {
        const x2 = r1[0].d.?;
        if (r1[1].keeps(rng, biased)) return .{ x2, r1[1].d.? };
        return .{ x2, r1[1].corr.sample(rng) };
    }
    const x2 = r1[0].corr.sample(rng);
    const q = &r2[x2];
    if (q.keeps(rng, biased)) return .{ x2, q.d.? };
    return .{ x2, q.corr.sample(rng) };
}

/// Wilson-Hilferty's chi-square quantile at `df` degrees of freedom, `z` standard deviations up.
fn chiQuantile(df: f64, z: f64) f64 {
    const h = 2.0 / (9.0 * df);
    const t = 1.0 - h + z * @sqrt(h);
    return df * t * t * t;
}

const Chi = struct { x2: f64 = 0, df: f64 = 0, bar: f64 = 0, impossible: u64 = 0, tv: f64 = 0 };

/// Pearson's chi-square of `counts` (of `n` trials) against `prob`, cells expected under 5 pooled into one (with every
/// draw the oracle gives probability 0).
fn chiSquare(counts: []const u64, prob: []const f64, n: u64) Chi {
    var c: Chi = .{};
    var pool_o: f64 = 0;
    var pool_e: f64 = 0;
    var cells: f64 = 0;
    const nf: f64 = @floatFromInt(n);
    for (counts, prob) |o_i, pr| {
        const o: f64 = @floatFromInt(o_i);
        c.tv += @abs(o / nf - pr) / 2;
        if (pr == 0) {
            // a draw the oracle filters out (a top-p boundary the verify row's rounding moved, or a defect): pooled
            c.impossible += o_i;
            pool_o += o;
            continue;
        }
        const e = nf * pr;
        if (e < 5) {
            pool_o += o;
            pool_e += e;
            continue;
        }
        c.x2 += (o - e) * (o - e) / e;
        cells += 1;
    }
    if (pool_e > 0 or pool_o > 0) {
        // the pooled cell expected at 1 at least: draws the oracle filters out still count where nothing small is
        const e = @max(pool_e, 1);
        c.x2 += (pool_o - e) * (pool_o - e) / e;
        cells += 1;
    }
    c.df = cells - 1;
    c.bar = chiQuantile(c.df, z_alarm);
    return c;
}

const buckets = 8;

/// One arm's draws at one setting against the oracle: the joint's cells and the rank buckets' joint.
fn judge(a: std.mem.Allocator, r1: []const Row, r2: []const Row, oracle0: []const f64, oracle1: []const []const f64, rank0: []const u8, rank1: []const []const u8, biased: bool, seed: u64) !struct { joint: Chi, ranks: Chi, accepted1: f64 } {
    const v = oracle0.len;
    const counts = try a.alloc(u64, v * v);
    @memset(counts, 0);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var kept1: u64 = 0;
    for (0..trials) |_| {
        const x = trial(r1, r2, rng, biased);
        counts[x[0] * v + x[1]] += 1;
        kept1 += @intFromBool(r1[0].d != null and x[0] == r1[0].d.?);
    }
    const prob = try a.alloc(f64, v * v);
    for (0..v) |i| for (0..v) |j| {
        prob[i * v + j] = oracle0[i] * oracle1[i][j];
    };
    // rank buckets under the oracle: x2's rank in p(. | t1), x3's in p(. | t1, x2)
    var bc: [buckets * buckets]u64 = @splat(0);
    var bp: [buckets * buckets]f64 = @splat(0);
    for (0..v) |i| {
        for (0..v) |j| {
            const cell = @as(usize, rank0[i]) * buckets + rank1[i][j];
            bc[cell] += counts[i * v + j];
            bp[cell] += prob[i * v + j];
        }
    }
    const ranks = chiSquare(&bc, &bp, trials);
    return .{ .joint = chiSquare(counts, prob, trials), .ranks = ranks, .accepted1 = @as(f64, @floatFromInt(kept1)) / trials };
}

// Bar: the module's doc.
test "hy4f gpu: sampled dfly: verify + finish rounds under the engine's sampled accept give the next two tokens' joint distribution of plain sampling (chi-square at 1e-6, T 1, the card's T 0.9, T 0.9 top_p 0.95; the drafter's drafts and planted argmax drafts); red: a biased accept (a top-2 draft always kept) fails it; finish settles as step does" {
    if (gt.skip()) return error.SkipZigTest;
    if (gt.tf32Run()) return error.SkipZigTest; // the oracle is the 1-row decode's f32 numerics: TF32 off
    const p = try dg.Proof.init();
    defer p.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const v: usize = p.c.vocab_size;
    const prompt = reference.proof_tokens;
    const p0: u32 = prompt.len;
    // the prompt's state on slot 1, its source row, and t1 (the prompt's argmax: a fixed first token)
    var cache0: gt.Dense = .{};
    defer cache0.deinit();
    const t1 = argmaxRow(try forwardLast(p, a, &cache0, &prompt, 0, 1));
    const tail0 = try tailOf(p, 1);
    try testing.expectEqual(p0, tail0.at);
    // the oracle's rows: plain decode of t1, then of every a after it (slot 2)
    var c1 = clone(&cache0);
    defer c1.deinit();
    const l0 = try forwardLast(p, a, &c1, &.{t1}, p0, 2);
    const l1 = try a.alloc([]f32, v);
    for (l1, 0..) |*o, i| {
        var c2 = clone(&c1);
        defer c2.deinit();
        o.* = try forwardLast(p, a, &c2, &.{@intCast(i)}, p0 + 1, 2);
    }
    // the plain path's argmax drafts (the planted arm): round 1 [g1, g2], round 2 from a: [argmax p(. | t1, a)]
    const g1 = argmaxRow(l0);
    const g2 = argmaxRow(l1[g1]);
    const g2s = try a.alloc(u32, v);
    for (l1, 0..) |row, i| g2s[i] = argmaxRow(row);
    // each arm's verifies: round 1 from the prompt's state, finish(0) (slot 3); round 2 from that state for every a
    // (slot 4). Arm 0 through the plugin's hooks; arm 2 is the red plant in the verify (each row the next row's logits).
    const Arm = struct { name: []const u8, r1: Verify, r2: []Verify };
    var arms: [3]Arm = undefined;
    for (&arms, [_][]const u8{ "drafter's drafts (NativeDrafter hooks)", "planted argmax drafts", "red: verify rows shifted (planted argmax drafts)" }, 0..) |*arm, name, ai| {
        arm.name = name;
        const plant1 = [_]u32{ g1, g2 };
        const pl1: round_mod.Plant = if (ai == 0) .{} else .{ .drafts = &plant1, .shift_logits = ai == 2 };
        var cr = clone(&cache0);
        defer cr.deinit();
        try seedTail(p, 3, tail0);
        arm.r1 = try verifyFinish(p, a, &cr, 3, t1, p0, pl1, 0, ai == 0);
        try testing.expect(arm.r1.rows >= 3);
        if (ai == 0) {
            // a seeded request repeats: the same verify from the same state, the same drafts and logits bit for bit
            var cq = clone(&cache0);
            defer cq.deinit();
            try seedTail(p, 3, tail0);
            const again = try verifyFinish(p, a, &cq, 3, t1, p0, .{}, 0, true);
            var differ: usize = 0;
            for (arm.r1.logits, again.logits) |x, y| differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            std.debug.print("hy4f gpu: sampled dfly repeat: the hooks' verify twice from one state: drafts {any} and {any}, {d} of {d} logit words differ\n", .{ arm.r1.ids[1..arm.r1.rows], again.ids[1..again.rows], differ, arm.r1.logits.len });
            try testing.expectEqual(arm.r1.rows, again.rows);
            try testing.expectEqualSlices(u32, arm.r1.ids[0..arm.r1.rows], again.ids[0..again.rows]);
            try testing.expectEqual(@as(usize, 0), differ);
        }
        const after = try tailOf(p, 3);
        try testing.expectEqual(p0 + 1, after.at);
        arm.r2 = try a.alloc(Verify, v);
        for (arm.r2, 0..) |*o, i| {
            var c2 = clone(&cr);
            defer c2.deinit();
            try seedTail(p, 4, after);
            const plant2 = [_]u32{g2s[i]};
            const pl2: round_mod.Plant = if (ai == 0) .{} else .{ .drafts = &plant2, .shift_logits = ai == 2 };
            o.* = try verifyFinish(p, a, &c2, 4, @intCast(i), p0 + 1, pl2, 0, ai == 0);
        }
        plugin.table.release_slot.?(p.model, 4);
        std.debug.print("hy4f gpu: sampled dfly {s}: round 1 verified {d} rows, drafts {any}; the plain path's argmaxes {d}, {d}\n", .{ name, arm.r1.rows, arm.r1.ids[1..arm.r1.rows], g1, g2 });
    }
    // the verify rows against the plain rows they verify (row 0: t1's decode; row 1: the first draft's)
    {
        var gap: f64 = 0;
        for (arms[0..2]) |arm| {
            for (arm.r1.logits[0..v], l0) |x, y| gap = @max(gap, @abs(@as(f64, x) - y));
            for (arm.r1.logits[v..][0..v], l1[arm.r1.ids[1]]) |x, y| gap = @max(gap, @abs(@as(f64, x) - y));
        }
        std.debug.print("hy4f gpu: sampled dfly: verify rows against the 1-row decode of the same tokens: max gap {e}\n", .{gap});
        try testing.expect(gap <= 1e-3);
    }
    var failed: usize = 0;
    for (settings, 0..) |s, si| {
        const o0 = try filtered(a, l0, s);
        const o1 = try a.alloc([]f64, v);
        for (o1, l1) |*o, row| o.* = try filtered(a, row, s);
        const k0 = try rankBuckets(a, o0);
        const k1 = try a.alloc([]u8, v);
        for (k1, o1) |*o, row| o.* = try rankBuckets(a, row);
        for (arms, 0..) |arm, ai| {
            const r1 = [_]Row{
                try Row.of(a, arm.r1.logits[0..v], arm.r1.ids[1], s),
                try Row.of(a, arm.r1.logits[v..][0..v], if (arm.r1.rows > 2) arm.r1.ids[2] else null, s),
            };
            const r2 = try a.alloc(Row, v);
            for (r2, arm.r2) |*o, vr| o.* = try Row.of(a, vr.logits[0..v], if (vr.rows > 1) vr.ids[1] else null, s);
            const seed: u64 = 0x5eed_0000 + si * 16 + ai * 4;
            const ok = try judge(a, &r1, r2, o0, o1, k0, k1, false, seed);
            const red = try judge(a, &r1, r2, o0, o1, k0, k1, true, seed + 1);
            std.debug.print("hy4f gpu: sampled dfly {s}, {s}: {d} trials, x2 = draft 1 in {d:.4}; joint chi2 {d:.1} df {d} (bar {d:.1}), TV {d:.5}, impossible {d}; rank buckets chi2 {d:.1} df {d} (bar {d:.1}); red (top-2 draft kept): joint chi2 {d:.1} (bar {d:.1}), ranks chi2 {d:.1} (bar {d:.1}), TV {d:.5}, x2 = draft 1 in {d:.4}\n", .{ s.name, arm.name, trials, ok.accepted1, ok.joint.x2, ok.joint.df, ok.joint.bar, ok.joint.tv, ok.joint.impossible, ok.ranks.x2, ok.ranks.df, ok.ranks.bar, red.joint.x2, red.joint.bar, red.ranks.x2, red.ranks.bar, red.joint.tv, red.accepted1 });
            if (ai == 2) {
                // the planted verify defect must fail under the engine's true accept
                try testing.expect(ok.joint.x2 > ok.joint.bar);
                continue;
            }
            if (ok.joint.x2 > ok.joint.bar or ok.ranks.x2 > ok.ranks.bar) failed += 1;
            // the red check must fail on the planted arm (its first draft is the row's top 1)
            if (ai == 1) try testing.expect(red.joint.x2 > red.joint.bar and red.ranks.x2 > red.ranks.bar);
        }
    }
    try testing.expectEqual(@as(usize, 0), failed);
}

// Bar: verify + finish(a) with planted drafts (the plain path's argmaxes, so a greedy round keeps them) leaves the state
// `step` with the same drafts leaves: the next drafted round's result and the decode step after it, bit for bit.
test "hy4f gpu: sampled dfly finish: verify + finish(a) settles the slot as step does with the same drafts: the next round and the decode step after it bit for bit" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try dg.Proof.init();
    defer p.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = reference.proof_tokens;
    const p0: u32 = prompt.len;
    var cache0: gt.Dense = .{};
    defer cache0.deinit();
    const t1 = argmaxRow(try forwardLast(p, a, &cache0, &prompt, 0, 1));
    const tail0 = try tailOf(p, 1);
    // the plain path's next two argmaxes as the drafts
    var cp = clone(&cache0);
    defer cp.deinit();
    const g1 = argmaxRow(try forwardLast(p, a, &cp, &.{t1}, p0, 2));
    const g2 = argmaxRow(try forwardLast(p, a, &cp, &.{g1}, p0 + 1, 2));
    const plant = [_]u32{ g1, g2 };
    // step on slot 3
    var cs = clone(&cache0);
    defer cs.deinit();
    try seedTail(p, 3, tail0);
    const t = [_]u32{t1};
    const ps = [_]u32{p0};
    const hs = [_]abi.Handle{&cs};
    const ids3 = [_]u32{3};
    var f = roundForward(&t, &ps, &hs, &ids3);
    f.mode = .decode;
    var res: round_mod.Result = .{};
    try round_mod.round(p.ld(), &f, .{ .drafts = &plant }, &res);
    try cs.truncate(@intCast(res.round.position), .{ .ctx = mlx.gpuStream().ctx });
    const acc = res.round.accepted;
    // verify + finish(acc) on slot 4
    var cv = clone(&cache0);
    defer cv.deinit();
    try seedTail(p, 4, tail0);
    _ = try verifyFinish(p, a, &cv, 4, t1, p0, .{ .drafts = &plant }, acc, false);
    // the next round (the drafter's own drafts) and a decode step, on each
    var outs: [2]struct { round: abi.Round, logits: []f32 } = undefined;
    for ([_]u32{ 3, 4 }, [_]*gt.Dense{ &cs, &cv }, &outs) |sl, cache, *o| {
        const t2 = [_]u32{res.round.next_token};
        const p2 = [_]u32{@intCast(res.round.position)};
        const h2 = [_]abi.Handle{cache};
        const sl2 = [_]u32{sl};
        var f2 = roundForward(&t2, &p2, &h2, &sl2);
        f2.mode = .decode;
        var r2: round_mod.Result = .{};
        try round_mod.round(p.ld(), &f2, .{}, &r2);
        try cache.truncate(@intCast(r2.round.position), .{ .ctx = mlx.gpuStream().ctx });
        o.round = r2.round;
        o.logits = try forwardLast(p, a, cache, &.{r2.round.next_token}, @intCast(r2.round.position), sl);
    }
    var differ: usize = 0;
    for (outs[0].logits, outs[1].logits) |x, y| differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
    std.debug.print("hy4f gpu: sampled dfly finish: step kept {d} of 2 planted drafts; the next round: step's {d} rows, {d} kept, next {d}; finish's {d} rows, {d} kept, next {d}; decode logits after: {d} of {d} words differ\n", .{ acc, outs[0].round.rows, outs[0].round.accepted, outs[0].round.next_token, outs[1].round.rows, outs[1].round.accepted, outs[1].round.next_token, differ, outs[0].logits.len });
    try testing.expect(acc > 0);
    try testing.expect(outs[0].round.rows > 1);
    try testing.expectEqual(outs[0].round.rows, outs[1].round.rows);
    try testing.expectEqual(outs[0].round.accepted, outs[1].round.accepted);
    try testing.expectEqual(outs[0].round.next_token, outs[1].round.next_token);
    try testing.expectEqualSlices(u32, outs[0].round.tokens[0..outs[0].round.n], outs[1].round.tokens[0..outs[1].round.n]);
    try testing.expectEqual(@as(usize, 0), differ);
}
