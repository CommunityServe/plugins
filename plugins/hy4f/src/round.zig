//! The DFly2 round on the slot's engine cache: the drafter's proposals from the committed token `t1` (`dfly.draft`) and
//! one target forward over `t1` and them (`dfly_block` rows at most; `verifyRows`), then the accept and the settle
//! (`settle`). Two forms share that one verify and that one settle:
//! - `round` (`NativeDrafter.step`, a greedy request): the accept against each verify row's argmax under the sampler's
//!   suppress mask, settled at once;
//! - `verify` + `finish` (`NativeDrafter.verify` and `finish`, a sampled request): the verified rows' ids and f32 logits
//!   go to the engine, which accepts under the request's sampling (the one-hot Leviathan rule over its filtered target
//!   probs: the drafts are the drafter's argmax, point masses, so `ForwardOut.draft_probs` stays unset whatever
//!   `Forward.draft_temperature` asks; mlx-serve src/engines/mlx/spec/dspark.zig `stochasticVerdict`); the verify stays
//!   open in the load (`Pending`, `Loaded.pending`) until `finish` settles the drafts the engine kept.
//! The verify appends every row it checks; the host settles the KV (every indexed layer's latent and token keys, every
//! sliding ring) to the round's position after it (`NativeDrafter`'s rows rule, `Forward.settles_round`). A host that
//! does not say so gets rounds with no drafts, which append exactly the row they commit. The settle rewinds the rest of
//! the slot's state itself: the Engram id history (layer 0's `.conv`) to the kept rows', and the drafter's source row
//! to the last kept row (its final hidden and selections). No draft from a stop id on is verified (`Forward.stop_ids`):
//! the turn ends there.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/round.zig (`Result`, `slotOf`, the accept loop, the
//! suppress mask, `Round`'s fill); edits: the DFly2 draft, no conv windows, the Engram history, the sampled half's
//! verify and finish over the same verify and settle (as hy4f-rules c6899bbb, on this line's per-load source rows).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const dump = @import("dump.zig");
const config = @import("../config.zig");
const model = @import("model.zig");
const load_mod = @import("load.zig");
const dfly = @import("dfly.zig");
const engram_hook = @import("engram_hook.zig");

const gpa = std.heap.c_allocator;
const max_rows = config.max_dfly_block;

pub const Result = struct {
    round: abi.Round = .{},
    /// The drafts verified (`round.rows - 1` of them) and each verify row's argmax (`round.rows`).
    drafts: [max_rows]u32 = @splat(0),
    argmax: [max_rows]u32 = @splat(0),
};

/// The proofs' hooks: drafts in place of the drafter's, and a planted wrong accept (the red check).
pub const Plant = struct {
    drafts: ?[]const u32 = null,
    /// Keeps one draft past the first the target rejects.
    accept_wrong: bool = false,
    /// `verify` hands each row the logits of the row after it (the sampled proof's red check).
    shift_logits: bool = false,
    /// (`Dfly.typical`'s red check) a typical keep compares the threshold with the wrong row's probability.
    typical_shift: bool = false,
};

/// `Dfly.typical`'s operands for a verify of `rows` rows whose row `i` checks draft `ids[1 + i]`: each row's probability
/// of its draft `[rows]` and its keep threshold min(1, delta x exp(-H)) `[rows]`, f32, from the rows' logits `[rows, V]`
/// (the suppress mask already applied, as -inf) at temperature 1. The last row checks no draft: its `ids[0]` entry is
/// a pad.
pub fn typicalRows(g: *ops.Graph, logits: ops.Array, ids: []const u32, rows: u32, delta: f32) !struct { p: ops.Array, thr: ops.Array } {
    var pick: [max_rows]u32 = undefined;
    for (0..rows) |i| pick[i] = if (i + 1 < rows) ids[1 + i] else ids[0];
    const lg = if (ops.dtype(logits) == .float32) logits else try g.astype(logits, .float32);
    const lse = try g.call(mlx.mlx_logsumexp_axis, .{ lg, @as(c_int, -1), true });
    const lp = try g.sub(lg, lse);
    // H = -sum p log p; a masked id's log p (-inf) clamped so its p (0) adds 0, as mlx-serve's entropy graph does
    const lpc = try g.maximum(lp, try g.scalar(-1e30, .float32));
    const neg_h = try g.sum(try g.mul(try g.exp(lp), lpc), -1, false);
    const thr = try g.minimum(try g.mulScalar(try g.exp(neg_h), delta), try g.scalar(1, .float32));
    const idx = try g.fromSlice(u32, pick[0..rows], &.{ @intCast(rows), 1 });
    const p = try g.reshape(try g.exp(try g.takeAlong(lp, idx, -1)), &.{@intCast(rows)});
    return .{ .p = p, .thr = thr };
}

/// The drafts a round keeps (`a`): the first `k` drafts' prefix whose each draft is its row's argmax (`arg`), or, under
/// `Dfly.typical` (`p`, `thr` from `typicalRows`), whose probability there exceeds the row's threshold (mlx-serve's
/// strict floor, `typicalAccept`). `lossy` counts the kept drafts that are not their row's argmax.
pub fn keptPrefix(drafts: []const u32, arg: []const u32, p: ?[]const f32, thr: ?[]const f32, shift: bool, lossy: *u32) u32 {
    var a: u32 = 0;
    lossy.* = 0;
    while (a < drafts.len) : (a += 1) {
        if (drafts[a] == arg[a]) continue;
        const pp = p orelse break;
        const pi = if (shift) @min(a + 1, @as(u32, @intCast(drafts.len))) else a;
        if (!(pp[pi] > thr.?[a])) break;
        lossy.* += 1;
    }
    return a;
}

/// Whether the host settles the slot's caches after the round (`Forward.settles_round`; an older host's `Forward` ends
/// before it).
pub fn hostSettles(f: *const abi.Forward) bool {
    return f.size >= @offsetOf(abi.Forward, "settles_round") + @sizeOf(bool) and f.settles_round;
}

/// The request's stop ids (`Forward.stop_ids`; none from a host whose `Forward` ends before them).
pub fn stopIds(f: *const abi.Forward) []const u32 {
    return if (f.size >= @offsetOf(abi.Forward, "stop_ids") + @sizeOf(abi.Span(u32))) f.stop_ids.slice() else &.{};
}

/// The drafts a round verifies: those before the first stop id, which ends the turn.
pub fn draftsBeforeStop(drafts: []const u32, stops: []const u32) u32 {
    for (drafts, 0..) |id, i| if (std.mem.indexOfScalar(u32, stops, id) != null) return @intCast(i);
    return @intCast(drafts.len);
}

var told_unsettled = std.atomic.Value(bool).init(false);

pub fn slotOf(f: *const abi.Forward) u32 {
    return if (f.slots.len > 0) f.slots.slice()[0] else 0;
}

/// One slot's forward of `ids` `[rows]` uint32 at `pos` (`host` the same ids on the host, which the Engram hashes; null
/// without an Engram): the Engram's rows read ahead and its id history moved on, the final normed hidden `[rows, H]` f32.
pub fn forwardSlot(ld: *load_mod.Loaded, g: *ops.Graph, cops: *const abi.CacheOps, cache: abi.Handle, ids: ops.Array, host: ?[]const u32, pos: u32, cap: ?*model.SelCap) !ops.Array {
    return forwardModel(ld, &ld.m, g, cops, cache, ids, host, pos, cap);
}

fn forwardModel(ld: *load_mod.Loaded, m: *const model.Model, g: *ops.Graph, cops: *const abi.CacheOps, cache: abi.Handle, ids: ops.Array, host: ?[]const u32, pos: u32, cap: ?*model.SelCap) !ops.Array {
    const e = ld.engram orelse return model.slot(m, g, cops, cache, ids, pos, null, cap);
    var hb: [2]u32 = undefined;
    const hist = try engram_hook.history(cops, cache, pos, &hb);
    const b = try e.prefetch(&.{.{ .ids = host.?, .history = hist }});
    defer e.finish(b);
    if (m.cfg.engram_ahead) engram_hook.readAhead(&ld.ahead, e, b, host.?, pos);
    const out_h = try model.slot(m, g, cops, cache, ids, pos, .{ .e = e, .b = b }, cap);
    try engram_hook.setHistory(cops, cache, hist, host.?);
    return out_h;
}

/// The Engram id history after a verify of `ids` (whose forward wrote all of them) that kept `ids[0 ..= a]`: the history
/// `before` the round moved on by the kept ids alone, as their serial forwards leave it.
pub fn rewindHistory(cops: *const abi.CacheOps, cache: abi.Handle, before: []const u32, ids: []const u32, a: u32) !void {
    try engram_hook.setHistory(cops, cache, before, ids[0 .. a + 1]);
}

/// The capture a forward hands `model.slot` for the drafter: each draft layer's index layer, from row `from`.
pub fn capture(d: *const dfly.Dfly, g: *ops.Graph, from: c_int, out: *[config.max_dfly_layers]ops.Array) model.SelCap {
    out.* = @splat(.{ .ctx = null });
    return .{ .g = g, .layers = d.cfg.index_layers[0..d.cfg.layers], .from = from, .out = out[0..d.cfg.layers] };
}

/// The source row a forward of `rows` rows at `pos` leaves when its row `r` is the last committed one: its hidden
/// `[1, H]` and selections `[1, pos + r + 1]` (`cap` taken from row `cap_from`), copied out of the forward's buffers
/// and evaluated asynchronously, so the slot's state pins none of them. The position after it is `pos + r + 1`.
pub fn keepTail(d: *dfly.Dfly, g: *ops.Graph, slot: u32, hidden: ops.Array, cap: *const model.SelCap, pos: u32, r: c_int) !void {
    const at: c_int = @as(c_int, @intCast(pos)) + r + 1;
    const ro = r - cap.from;
    var outs: [config.max_dfly_layers + 1]ops.Array = undefined;
    outs[0] = try g.call(mlx.mlx_copy, .{try g.sliceAxis(hidden, 0, r, r + 1)});
    var n: usize = 1;
    var sel: [config.max_dfly_layers]ops.Array = @splat(.{ .ctx = null });
    for (cap.out, 0..) |s, i| if (s.ctx != null) {
        sel[i] = try g.call(mlx.mlx_copy, .{try g.slice(s, &.{ ro, 0 }, &.{ ro + 1, at })});
        outs[n] = sel[i];
        n += 1;
    };
    const v = mlx.mlx_vector_array_new_data(&outs, n);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_async_eval(v));
    d.setTail(slot, @intCast(at), outs[0], sel[0..cap.out.len]);
}

/// The slot's request line (`ModelTable.meters`, beside the engine's `[spec-stats]`), the counters then reset; empty
/// before any round: rounds (`attempts`), drafts kept (`accepts`) and verified (`drafted`), drafts kept a round
/// (`avg_per_round`, as the engine's PLD line counts it) and tokens committed a round (`tokens_per_round` = that + 1).
pub fn meterLine(d: *dfly.Dfly, slot: u32, buf: []u8) []const u8 {
    const t = d.findTail(slot) orelse return "";
    if (t.rounds == 0) return "";
    const r: f64 = @floatFromInt(t.rounds);
    const acc: f64 = @floatFromInt(t.accepted);
    const head = std.fmt.bufPrint(buf, "[dfly-stats] mode=dfly attempts={d} accepts={d} drafted={d} avg_per_round={d:.3} tokens_per_round={d:.3} drafts={d}", .{ t.rounds, t.accepted, t.drafted, acc / r, (acc + r) / r, d.cfg.drafts }) catch "";
    // `Dfly.typical`: the delta, and the kept drafts that were not their row's argmax (the tokens that differ from
    // the exact accept's choice at their own prefix)
    const tail = if (d.cfg.typical > 0) std.fmt.bufPrint(buf[head.len..], " typical={d:.3} lossy_accepts={d}", .{ d.cfg.typical, t.lossy }) catch "" else "";
    const confidence = if (t.confidence_count > 0) std.fmt.bufPrint(buf[head.len + tail.len ..], " mean_confidence={d:.3}", .{
        t.confidence_sum / @as(f64, @floatFromInt(t.confidence_count)),
    }) catch "" else "";
    if (t.propose_ns != 0) kit.log.info("hy4f-cost rounds={d} proposal_us={d:.2} verify_us={d:.2}\n", .{ t.rounds, @as(f64, @floatFromInt(t.propose_ns)) / (r * 1000), @as(f64, @floatFromInt(t.verify_ns)) / (r * 1000) });
    if (d.cfg.adaptive and t.propose_ns != 0) kit.log.info("hy4f-adaptive checked 0/1/2/3={d}/{d}/{d}/{d}\n", .{ t.policy.widths[0], t.policy.widths[1], t.policy.widths[2], t.policy.widths[3] });
    if (d.cfg.adaptive and t.propose_ns != 0) kit.log.info("hy4f-adaptive checked 4/5/6/7={d}/{d}/{d}/{d}\n", .{ t.policy.widths[4], t.policy.widths[5], t.policy.widths[6], t.policy.widths[7] });
    t.policy = .{};
    t.propose_ns = 0;
    t.verify_ns = 0;
    t.rounds = 0;
    t.lossy = 0;
    t.drafted = 0;
    t.accepted = 0;
    t.confidence_sum = 0;
    t.confidence_count = 0;
    return buf[0 .. head.len + tail.len + confidence.len];
}

fn ns() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// One verify: its rows and what its settle reads (graph arrays in `round`; in `Pending`, references the load holds
/// between `verify` and `finish`).
pub const Verified = struct {
    start_ns: u64 = 0,
    middle_ns: u64 = 0,
    cops: *const abi.CacheOps,
    cache: abi.Handle,
    p0: u32,
    /// The engine's slot id (`slotOf`): whose source row the settle moves.
    slot: u32 = 0,
    /// The drafts verified (`rows - 1`).
    k: u32 = 0,
    rows: u32 = 1,
    ids: [max_rows]u32 = @splat(0),
    /// The Engram id history before the round (`nh` ids; none without an Engram): the rewind writes the kept rows' after it.
    hist: [2]u32 = @splat(0),
    nh: usize = 0,
    /// The verify's final hidden `[rows, H]` and each draft layer's selections from row 0 (`sel[0..n_sel]`).
    hidden: ops.Array = .{ .ctx = null },
    sel: [config.max_dfly_layers]ops.Array = @splat(.{ .ctx = null }),
    n_sel: usize = 0,
    confidence_sum: f64 = 0,
    confidence_count: u32 = 0,
};

/// A sampled round's open verify (`verify` until `finish`; the ABI's `finish` names no slot, and a `verify` while one
/// is open discards the open one), in the load (`Loaded.pending`).
pub const Pending = struct {
    open: bool = false,
    v: Verified = .{ .cops = undefined, .cache = null, .p0 = 0 },
    /// The sampled verify's engagement line, once a load.
    said: bool = false,

    /// Its references dropped (a `finish`, a new `verify`, the slot's release, the unload).
    pub fn clear(p: *Pending) void {
        if (!p.open) return;
        if (p.v.hidden.ctx != null) _ = mlx.mlx_array_free(p.v.hidden);
        for (p.v.sel[0..p.v.n_sel]) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        p.* = .{ .said = p.said };
    }
};

/// The verify both forms share: from the slot's source row (at `p0`), at most `min(drafts, accept_cap)` drafts (the
/// planted ones in a proof), none while the source row is not at `p0` (then the round is a plain decode step that sets
/// it) nor on a host that does not settle, none from a stop id on; then one forward over `t1` and them in `g` (the
/// selections into `sel_out`). Returns the verify and its logits `[rows, vocab]` (the head's dtype).
fn verifyRows(ld: *load_mod.Loaded, f: *const abi.Forward, plant: Plant, greedy: bool, g: *ops.Graph, sel_out: *[config.max_dfly_layers]ops.Array) !struct { v: Verified, logits: ops.Array } {
    const m = &ld.m;
    const d = ld.dfly orelse return error.Hy4fNoDrafter;
    // A host without the native round's cache hands a native round none: this model's KV is the engine's.
    const cops = f.cache_ops orelse return error.Hy4fRoundWithoutEngineCache;
    if (f.caches.len != 1 or f.tokens.len != 1 or f.positions.len != 1) return error.Hy4fRoundNotOneSlot;
    const cache = f.caches.slice()[0];
    const p0 = f.positions.slice()[0];
    const t1 = f.tokens.slice()[0];
    if (t1 >= m.cfg.vocab_size) return error.Hy4fTokenPastVocabulary;
    const slot = slotOf(f);
    const tail = d.tailFor(slot);
    var k: u32 = @min(d.cfg.drafts, f.accept_cap);
    if (plant.drafts) |pd| k = @min(k, @as(u32, @intCast(pd.len))) else if (tail.at != p0 or tail.hidden.ctx == null) k = 0;
    // A host that does not settle the caches would keep a verify's rejected rows: no drafts there.
    if (!hostSettles(f)) {
        k = 0;
        if (!told_unsettled.swap(true, .monotonic)) kit.log.warn("hy4f: this mlx-serve does not settle the caches after a draft round (Forward.settles_round): the drafter stays off\n", .{});
    }
    var v: Verified = .{ .cops = cops, .cache = cache, .p0 = p0, .slot = slot };
    v.start_ns = ns();
    v.ids[0] = t1;
    if (plant.drafts) |pd| {
        @memcpy(v.ids[1 .. 1 + k], pd[0..k]);
    } else if (k > 0) {
        const adaptive = greedy and d.cfg.adaptive;
        if (adaptive) k = tail.policy.proposalCap(k);
        const dr = try dfly.draft(d, m, g, cops, cache, tail, t1, p0, k);
        if (dr.confidence) |a| {
            try ops.evalMany(&.{ dr.tokens, a });
            const values = mlx.mlx_array_data_float32(a) orelse return error.NoData;
            for (values[0..k]) |p| if (!std.math.isFinite(p)) return error.Hy4fDflyNonFiniteConfidence;
            if (adaptive) k = tail.policy.choose(values[0..k]);
            for (values[0..k]) |p| v.confidence_sum += p;
            v.confidence_count = k;
        } else try ops.eval(dr.tokens);
        const toks = mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData;
        @memcpy(v.ids[1 .. 1 + k], toks[0..k]);
    }
    v.middle_ns = ns();
    k = draftsBeforeStop(v.ids[1 .. 1 + k], stopIds(f));
    v.k = k;
    v.rows = k + 1;
    if (ld.engram != null) {
        var hb: [2]u32 = undefined;
        const h = try engram_hook.history(cops, cache, p0, &hb);
        @memcpy(v.hist[0..h.len], h);
        v.nh = h.len;
    }
    var cap = capture(d, g, 0, sel_out);
    const id_arr = try g.fromSlice(u32, v.ids[0..v.rows], &.{@intCast(v.rows)});
    // Keep prefill, the one-token target, and the proposal network unchanged.
    var verifier = ld.m;
    verifier.rowwise_verify = greedy and d.cfg.adaptive and m.cfg.bf16_kvb;
    v.hidden = try forwardModel(ld, &verifier, g, cops, cache, id_arr, v.ids[0..v.rows], p0, &cap);
    v.n_sel = cap.out.len;
    @memcpy(v.sel[0..v.n_sel], cap.out);
    const logits = try model.head(m, g, v.hidden);
    if (dump.dir(p0)) |dir| {
        try dump.write(dir, p0, "verify_ids", id_arr, m.s);
        try dump.write(dir, p0, "verify_logits", logits, m.s);
    }
    return .{ .v = v, .logits = logits };
}

/// The settle both forms share, after a verify `v` that kept `t1` and its first `a` drafts (the host settles the KV to
/// `p0 + 1 + a`): the Engram history rewound to the kept rows', the slot's source row moved to the last kept row, the
/// slot's counters (`lossy`: the kept drafts that were not their row's argmax, `Dfly.typical`'s greedy rounds only).
fn settle(ld: *load_mod.Loaded, g: *ops.Graph, v: *const Verified, a: u32, lossy: u32) !void {
    const d = ld.dfly orelse return error.Hy4fNoDrafter;
    if (ld.engram != null) try rewindHistory(v.cops, v.cache, v.hist[0..v.nh], v.ids[0..v.rows], a);
    const cap: model.SelCap = .{ .g = g, .layers = d.cfg.index_layers[0..d.cfg.layers], .from = 0, .out = @constCast(v.sel[0..v.n_sel]) };
    try keepTail(d, g, v.slot, v.hidden, &cap, v.p0, @intCast(a));
    const t = d.tailFor(v.slot);
    t.rounds += 1;
    t.drafted += v.k;
    t.accepted += a;
    t.lossy += lossy;
    t.confidence_sum += v.confidence_sum;
    t.confidence_count += v.confidence_count;
}

/// One greedy round (`NativeDrafter.step`): the verify (`verifyRows`), the accept against each row's argmax under the
/// sampler's suppress mask, the settle. At most `min(drafts, accept_cap)` drafts, none while the slot's source row is
/// not at `p0` (then the round is a plain decode step that sets it).
pub fn round(ld: *load_mod.Loaded, f: *const abi.Forward, plant: Plant, res: *Result) !void {
    const m = &ld.m;
    var g = ops.Graph.init(gpa, m.s);
    defer g.deinit();
    var sel_out: [config.max_dfly_layers]ops.Array = undefined;
    const vr = try verifyRows(ld, f, plant, true, &g, &sel_out);
    const v = &vr.v;
    var logits = vr.logits;
    if (f.suppress_mask.ctx) |mp| {
        const mask: ops.Array = .{ .ctx = mp };
        if (ops.shape(mask)[0] == ops.shape(logits)[1]) {
            logits = try g.where(mask, try g.scalar(-std.math.inf(f32), .float32), logits);
        }
    }
    const best = try g.astype(try g.argmax(logits, -1, false), .uint32);
    const k = v.k;
    const d = ld.dfly.?;
    // `Dfly.typical`: each row's probability of its draft and its keep threshold, evaluated with the argmax
    const typ = if (d.cfg.typical > 0 and k > 0) try typicalRows(&g, logits, v.ids[0..v.rows], v.rows, d.cfg.typical) else null;
    if (typ) |tr| try ops.evalMany(&.{ best, tr.p, tr.thr }) else try ops.eval(best);
    const arg = mlx.mlx_array_data_uint32(best) orelse return error.NoData;
    var lossy: u32 = 0;
    var a: u32 = 0;
    if (typ) |tr| {
        const pp = mlx.mlx_array_data_float32(tr.p) orelse return error.NoData;
        const th = mlx.mlx_array_data_float32(tr.thr) orelse return error.NoData;
        a = keptPrefix(v.ids[1 .. 1 + k], arg[0..k], pp[0..v.rows], th[0..v.rows], plant.typical_shift, &lossy);
    } else a = keptPrefix(v.ids[1 .. 1 + k], arg[0..k], null, null, false, &lossy);
    if (plant.accept_wrong and a < k) a += 1;
    // the rewind (the host settles the KV to p0 + 1 + a)
    try settle(ld, &g, v, a, lossy);
    const metrics = d.tailFor(v.slot);
    if (d.cfg.adaptive and plant.drafts == null) metrics.policy.observe(v.k, a);
    metrics.propose_ns += v.middle_ns - v.start_ns;
    metrics.verify_ns += ns() - v.middle_ns;
    res.round = .{ .n = 1 + a, .accepted = a, .next_token = arg[a], .rows = v.rows, .position = v.p0 + 1 + a };
    @memcpy(res.round.tokens[0 .. 1 + a], v.ids[0 .. 1 + a]);
    @memcpy(res.drafts[0..k], v.ids[1..v.rows]);
    @memcpy(res.argmax[0..v.rows], arg[0..v.rows]);
}

/// The first half of a sampled round (`NativeDrafter.verify`): the verify (`verifyRows`, the same as `round`'s), its
/// rows' ids in `out.round.tokens[0..n]` (`t1` first; `n` = `rows`) and their logits `[n, vocab]` f32 in `out.logits`
/// (unmasked: the engine's filter applies the request's suppress mask, temperature, top-k, top-p and min-p), the verify
/// kept open in the load until `finish`. A verify while one is open discards the open one. `plant.shift_logits` (a
/// proof's red check) hands each row the logits of the row after it.
pub fn verify(ld: *load_mod.Loaded, f: *const abi.Forward, plant: Plant, out: *abi.ForwardOut) !void {
    const m = &ld.m;
    ld.pending.clear();
    var g = ops.Graph.init(gpa, m.s);
    defer g.deinit();
    var sel_out: [config.max_dfly_layers]ops.Array = undefined;
    const vr = try verifyRows(ld, f, plant, false, &g, &sel_out);
    const v = vr.v;
    var logits = if (ops.dtype(vr.logits) == .float32) vr.logits else try g.astype(vr.logits, .float32);
    if (plant.shift_logits and v.rows > 1) {
        const r: c_int = @intCast(v.rows);
        logits = try g.concat(&.{ try g.sliceAxis(logits, 0, 1, r), try g.sliceAxis(logits, 0, r - 1, r) }, 0);
    }
    // what `finish` settles: the verify's rows and references on its hidden and selections, past this graph
    ld.pending = .{ .open = true, .v = v, .said = ld.pending.said };
    ld.pending.v.hidden = g.escape(v.hidden);
    for (v.sel[0..v.n_sel], ld.pending.v.sel[0..v.n_sel]) |x, *o| o.* = if (x.ctx == null) .{ .ctx = null } else g.escape(x);
    out.logits = .{ .ctx = g.escape(logits).ctx };
    out.round = .{ .n = v.rows, .rows = v.rows, .position = v.p0 };
    @memcpy(out.round.tokens[0..v.rows], v.ids[0..v.rows]);
    if (!ld.pending.said) {
        ld.pending.said = true;
        kit.log.info("hy4f: the drafter serves a sampled request: NativeDrafter.verify verified {d} drafts in {d} rows, the engine accepts under the request's sampling and finish keeps what it accepts\n", .{ v.k, v.rows });
    }
}

/// The second half (`NativeDrafter.finish`): keeps `t1` and the first `accepted` drafts of the open verify (`settle`, as
/// `round` does), the model's position after them in `out.round.position`; the open verify closed.
pub fn finish(ld: *load_mod.Loaded, accepted: u32, out: *abi.ForwardOut) !void {
    if (!ld.pending.open) return error.Hy4fFinishWithoutVerify;
    defer ld.pending.clear();
    const v = &ld.pending.v;
    if (accepted > v.k) return error.Hy4fFinishPastTheVerify;
    var g = ops.Graph.init(gpa, ld.m.s);
    defer g.deinit();
    // the engine's exact sampled accept: `Dfly.typical` (a greedy round's lossy keep) does not apply here
    try settle(ld, &g, v, accepted, 0);
    out.round = .{ .n = 1 + accepted, .accepted = accepted, .rows = v.rows, .position = v.p0 + 1 + accepted };
    @memcpy(out.round.tokens[0 .. 1 + accepted], v.ids[0 .. 1 + accepted]);
}
