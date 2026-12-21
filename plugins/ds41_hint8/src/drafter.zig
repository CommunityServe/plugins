//! DSpark behind the engine's served-drafter seam (`abi.NativeDrafter`). mlx-serve's in-tree deepseek_v41 runs its
//! rounds on an engine-private path (the engine's `spec/dspark.zig` and `spec/dspark_group.zig` calling the module); an
//! outside plugin has only the seam, so the engine's served-drafter rounds decide what each round runs (its round
//! ladder, its copies of the context in `Forward.draft_ids`, its sampled accept and its typical rule) and this file runs
//! them on the copied module's own round functions, as mlx-serve PR 1256's engine did:
//! - `step`: a greedy round, the module's exact argmax accept (`dsparkRoundWith`, under the sampler's suppress mask);
//! - `verify` + `finish`: a sampled round, the engine accepting under the request's sampling: `verify` leaves the
//!   module's verify open and hands the rows' logits (and, with `draft_temperature`, the drafts' law, as
//!   `DS41_HINT8_DRAFT_SAMPLE` draws them), `finish` keeps what the engine accepted;
//! - `verify_group` + `finish_group`: several slots' rounds as one batched verify (`extendBatched`), the stages drafting
//!   every staging slot's block in one pass (`dsparkDraftBatched`), as PR 1256's `moduleGroupRound`; `group_width` 16
//!   where the module batches (no pair, no streamed bank, not exact's whole-row path, not `DS41_HINT8_EXACT=solo`),
//!   else 1;
//! - the width a round verifies: PR 1256's DSpark round policy (`policy2.zig`, `MLX_SERVE_DSPARK_POLICY2` modeled, its
//!   default) per slot over the confidence head, its drafting backoff (a skipped round verifies `t1` alone), its rate
//!   counting the engine's plain ticks (`plainTicks`);
//! - a request's prompt ids join the draft vocabulary at its first solo round (`DS41_HINT8_DRAFT_VOCAB_PROMPT`,
//!   `draftPromptVocab`), recorded from the engine's `resume_prompt` / `begin_prompt` (`notePrompt`);
//! - `default_typical`: `DS41_HINT8_PRECISION=lossy`'s typical pair, which the engine applies to a sampled request whose
//!   acceptance nothing else set.

const std = @import("std");
const kit = @import("mlx_serve");
const env = @import("env.zig");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("ds41/deepseek_v41.zig");
const runner = @import("ds41/plugin.zig");
const policy2 = @import("policy2.zig");
/// `MLX_SERVE_DIAG=dsv41-phase`: a round's unit closes here, where the engine's seam finishes it (the in-tree engine's
/// `dsparkObserve` is not called by a plugin).
const pp = @import("phase_prof.zig");
const config = @import("../config.zig");

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

pub const native_drafter = abi.NativeDrafter{
    .step = &step,
    .verify = &verify,
    .finish = &finish,
    .verify_group = &verifyGroup,
    .finish_group = &finishGroup,
    .group_width = &groupWidth,
    .default_typical = &defaultTypical,
};

/// The most slots one group round carries: the module's batch (`dsv41.region_rows`), the engine's `max_native_group`.
const max_group: usize = dsv41.region_rows;

/// A slot of a loaded model.
const Key = struct { m: usize, slot: u32 };

fn keyOf(mp: *anyopaque, slot: u32) Key {
    return .{ .m = @intFromPtr(mp), .slot = slot };
}

/// What a slot keeps between its rounds, until the engine releases it (`released`).
const Lane = struct {
    /// PR 1256's round policy, priced in plain steps (`modeled`): the widths depend on the drafts and verdicts alone.
    policy: policy2.Policy = .{ .modeled = true },
    /// A round ran: the engine's plain ticks of this slot count in the policy's rate.
    rounds: bool = false,
    /// The state's draft-vocabulary mode is this request's (`draftPromptVocab` or `draftVocabMode`).
    moded: bool = false,
    /// The request's prompt ids joined the draft vocabulary (`draftPromptVocab`, its first solo round).
    prompted: bool = false,
    /// The request's prompt ids (`notePrompt`), until its first solo round reads them.
    prompt: []u32 = &.{},

    fn dropPrompt(l: *Lane) void {
        if (l.prompt.len > 0) gpa.free(l.prompt);
        l.prompt = &.{};
    }
};

var lanes: std.AutoHashMapUnmanaged(Key, Lane) = .empty;

fn laneOf(mp: *anyopaque, slot: u32) !*Lane {
    const gop = try lanes.getOrPut(gpa, keyOf(mp, slot));
    if (!gop.found_existing) gop.value_ptr.* = .{};
    return gop.value_ptr;
}

/// Drops `slot`'s policy/prompt lane (pure Zig, no MLX calls; shared with `mlx-free-test`).
fn dropLane(mp: *anyopaque, slot: u32) void {
    if (lanes.fetchRemove(keyOf(mp, slot))) |kv| {
        var l = kv.value;
        l.dropPrompt();
    }
}

/// Drops all policy/prompt lanes owned by `mp` without heap allocation (pure Zig).
fn dropLanesForModel(mp: *anyopaque) void {
    const m_id = @intFromPtr(mp);
    while (true) {
        var found: ?Key = null;
        var it = lanes.keyIterator();
        while (it.next()) |kp| {
            if (kp.m == m_id) {
                found = kp.*;
                break;
            }
        }
        const k = found orelse break;
        if (lanes.fetchRemove(k)) |kv| {
            var l = kv.value;
            l.dropPrompt();
        }
    }
}

/// The engine released `slot`: clean any open solo/group verify owned by `(mp, slot)` before its state is freed,
/// and drop the slot's policy/prompt lane.
pub fn released(mp: *anyopaque, slot: u32) void {
    const key = keyOf(mp, slot);
    dropLane(mp, slot);
    if (open) |stale| if (stale.key.m == key.m and stale.key.slot == slot) {
        var o = stale;
        open = null;
        const mdl = runner.moduleOf(mp);
        if (runner.slotState(mp, slot)) |live| {
            if (live.gen == o.gen and live.st.verify != null) {
                if (dsv41.dsparkFinish(mdl, gpa, live.st, &o.p, 0, 0)) |r| {
                    var kept = r;
                    kept.deinit(gpa);
                } else |_| {}
            }
        }
        o.p.deinit();
    };
    if (group) |*g| if (g.mp == key.m) {
        const mdl = runner.moduleOf(mp);
        var any_open = false;
        for (0..g.n) |k| {
            if (!g.closed[k] and g.slots[k] == slot) {
                if (g.drafted) {
                    if (runner.slotState(mp, slot)) |live| {
                        if (live.gen == g.gens[k] and live.st.verify != null) {
                            dsv41.finishVerify(mdl, gpa, live.st, 1) catch {};
                        }
                    }
                }
                g.closed[k] = true;
            }
            if (!g.closed[k]) any_open = true;
        }
        if (!any_open) group = null;
    };
}

/// The engine is unloading model instance `mp`: close any stale open verify/group and drop all lanes owned by `mp`.
pub fn unloaded(mp: *anyopaque) void {
    closeStale(mp, runner.moduleOf(mp));
    dropLanesForModel(mp);
}

/// The engine handed `slot` its prompt (`CacheHooks.resume_prompt`, `AuxHooks.begin_prompt`): kept, first sight only,
/// for the draft vocabulary of the slot's first solo round.
pub fn notePrompt(mp: *anyopaque, slot: u32, prompt: []const u32) void {
    if (!dsv41.draftPromptWanted() or prompt.len == 0) return;
    const l = laneOf(mp, slot) catch return;
    if (l.prompted or l.prompt.len > 0) return;
    l.prompt = gpa.dupe(u32, prompt) catch return;
}

/// Plain decode forwards of `slots` (the engine's plain ticks): each one a round's worth of the policy's rate.
pub fn plainTicks(mp: *anyopaque, slots: []const u32) void {
    for (slots) |slot| if (lanes.getPtr(keyOf(mp, slot))) |l| if (l.rounds) l.policy.plainDone(1, 1);
}

/// One open sampled verify (`verify` .. `finish`): one request's round at a time, bound to `(key, gen)`.
const Open = struct {
    p: dsv41.DsparkPending,
    key: Key,
    gen: u64,
    kind: Kind,
    /// Drafts the stages made before the policy's cut, and their confidence logits.
    drafted: usize = 0,
    conf: [policy2.MAX_DRAFTS]f32 = @splat(0),
};
var open: ?Open = null;

/// One open group verify (`verify_group` .. `finish_group`), bound to `(mp, slots[k], gens[k])` per lane.
const Group = struct {
    mp: usize,
    n: usize,
    slots: [max_group]u32,
    gens: [max_group]u64,
    closed: [max_group]bool = @splat(false),
    /// The verify carried drafts (rows past one a slot): its states hold an open verify chunk.
    drafted: bool,
    lanes: [max_group]GroupLane,
};
const GroupLane = struct { kind: Kind, verified: usize, drafted: usize, conf: [policy2.MAX_DRAFTS]f32 };
var group: ?Group = null;

/// Where a round's drafts came from: the stages (`staged`, the policy's), the engine's copy of the context (`copy`), or
/// none (`skipped`: the backoff or the engine's cap of 0; the round verifies `t1` alone, a plain tick's worth).
const Kind = enum { staged, copy, skipped };

fn refuse(comptime why: []const u8) Verdict {
    return Verdict.refuse(.failed, "ds41_hint8: " ++ why);
}

fn failed(e: anyerror) Verdict {
    std.log.err("ds41_hint8: a DSpark round failed: {t}", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// An open verify or group the engine never finished (its accept failed or a slot aborted) keeps nothing past `t1`,
/// finalized per-slot only when the slot's live state generation still matches and `st.verify != null`.
fn closeStale(mp: *anyopaque, mdl: *dsv41.Dsv41Model) void {
    const m_id = @intFromPtr(mp);
    if (open) |stale| if (stale.key.m == m_id) {
        var o = stale;
        open = null;
        const st_opt: ?*dsv41.State = if (o.key.slot != 0) blk: {
            const live = runner.slotState(mp, o.key.slot) orelse break :blk null;
            break :blk if (live.gen == o.gen and live.st.verify != null) live.st else null;
        } else if (mdl.dec_state) |*s| blk: {
            break :blk if (mdl.state_gen == o.gen and s.verify != null) s else null;
        } else null;
        if (st_opt) |st| if (dsv41.dsparkFinish(mdl, gpa, st, &o.p, 0, 0)) |r| {
            var kept = r;
            kept.deinit(gpa);
        } else |_| {};
        o.p.deinit();
    };
    if (group) |g| if (g.mp == m_id) {
        group = null;
        if (!g.drafted) return;
        for (0..g.n) |k| {
            if (g.closed[k]) continue;
            const live = runner.slotState(mp, g.slots[k]) orelse continue;
            if (live.gen == g.gens[k] and live.st.verify != null) {
                dsv41.finishVerify(mdl, gpa, live.st, 1) catch {};
            }
        }
    };
}

/// What a round starts from: the module, its active state, `t1`, and the slot's lane.
const Entry = struct {
    mdl: *dsv41.Dsv41Model,
    st: *dsv41.State,
    t1: u32,
    lane: *Lane,
    owned_suppress: mlx.mlx_array = .{ .ctx = null },

    fn deinit(e: Entry) void {
        if (e.owned_suppress.ctx != null) {
            e.mdl.suppress = .{ .ctx = null };
            _ = mlx.mlx_array_free(e.owned_suppress);
        }
    }
};

fn enter(mp: *anyopaque, f: *const abi.Forward, out: *const abi.ForwardOut, greedy: bool) union(enum) { ok: Entry, no: Verdict } {
    if (out.size < @sizeOf(abi.ForwardOut)) return .{ .no = refuse("the host's ForwardOut has no round") };
    const mdl = runner.moduleOf(mp);
    if (mdl.dspark == null) return .{ .no = refuse("the DSpark stages are not loaded") };
    if (f.tokens.len != 1) return .{ .no = refuse("a round starts from one committed token") };
    closeStale(mp, mdl);
    const st = if (mdl.dec_state) |*s| s else return .{ .no = refuse("no state to draft from (no prompt forward yet)") };
    if (f.positions.len > 0 and st.n != f.positions.slice()[0]) return .{ .no = refuse("the position does not follow the model's state") };
    const slot: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    const lane = laneOf(mp, slot) catch return .{ .no = refuse("out of memory") };
    // The policy reads each draft's confidence (PR 1256's engine set it for an active DSpark request).
    mdl.ds_want_conf = true;
    // A request's draft vocabulary before its first solo round: the file's ids and its prompt's (a sampled request
    // drafts every id), after any group round's mode.
    if (!lane.prompted) {
        dsv41.draftPromptVocab(mdl, st, lane.prompt, greedy) catch |e| return .{ .no = failed(e) };
        lane.prompted = true;
        lane.moded = true;
        lane.dropPrompt();
    }
    lane.rounds = true;
    var owned_suppress: mlx.mlx_array = .{ .ctx = null };
    if (kit.zeroMlxEnabled() and f.suppress_mask.ctx != null) {
        owned_suppress = kit.importEdgeSuppressMask(.{ .ctx = f.suppress_mask.ctx }) catch |err| return .{ .no = failed(err) };
        mdl.suppress = owned_suppress;
    } else {
        mdl.suppress = .{ .ctx = f.suppress_mask.ctx };
    }
    return .{ .ok = .{ .mdl = mdl, .st = st, .t1 = f.tokens.slice()[0], .lane = lane, .owned_suppress = owned_suppress } };
}

/// A round's drafts, their law `q` when drawn, and what the policy learns from: the stages' drafts before its cut.
const Plan = struct {
    d: dsv41.DsparkDraft,
    q: mlx.mlx_array = .{ .ctx = null },
    kind: Kind,
    drafted: usize = 0,

    fn deinit(p: *Plan) void {
        p.d.deinit(gpa);
        if (p.q.ctx != null) _ = mlx.mlx_array_free(p.q);
    }
};

/// `t1` alone: a round that verifies no draft.
fn alone(t1: u32) !dsv41.DsparkDraft {
    const ids = try gpa.alloc(u32, 1);
    ids[0] = t1;
    return .{ .ids = ids, .len = 0, .logits = &.{}, .confidence = &.{} };
}

/// The engine's copy of the context after `t1`.
fn copied(t1: u32, copy: []const u32) !dsv41.DsparkDraft {
    const ids = try gpa.alloc(u32, copy.len + 1);
    ids[0] = t1;
    @memcpy(ids[1..], copy);
    return .{ .ids = ids, .len = copy.len, .logits = &.{}, .confidence = &.{} };
}

/// The drafts a solo round verifies: the engine's copy, or the stages' block (drawn from the drafts' own law when
/// `sample`) cut by the slot's policy, or `t1` alone where the backoff skips the round; at most `accept_cap`, the
/// module's verify width, and none from the first stop id on.
fn plan(e: Entry, f: *const abi.Forward, sample: bool) !Plan {
    if (f.draft_ids.len > 0) {
        var c: Plan = .{ .d = try copied(e.t1, f.draft_ids.slice()), .kind = .copy };
        trim(&c.d, f, e.mdl);
        return c;
    }
    if (f.accept_cap == 0 or !e.lane.policy.drafting.shouldDraft()) return .{ .d = try alone(e.t1), .kind = .skipped };
    var p: Plan = .{ .d = undefined, .kind = .staged };
    if (sample) {
        const sd = try sampled(e, f.draft_temperature, f.draft_seed);
        p.d = sd.d;
        p.q = sd.q;
    } else p.d = try dsv41.dsparkDraft(e.mdl, gpa, e.st, e.t1);
    p.drafted = p.d.len;
    cut(&p.d, &e.lane.policy);
    trim(&p.d, f, e.mdl);
    return p;
}

/// The policy's cut of a stage block: the drafts whose acceptance buys more than their rows cost.
fn minDraftsOverride() usize {
    const raw = env.getenvPrefixed("DSPARK_MIN_DRAFTS") orelse return 0;
    const s = std.mem.span(raw);
    if (s.len == 0) return 0;
    return std.fmt.parseInt(usize, s, 10) catch 0;
}

fn cut(d: *dsv41.DsparkDraft, pol: *const policy2.Policy) void {
    const want = pol.verifyDrafts(d.confidence[0..@min(d.len, d.confidence.len)], 1);
    const floor_d = minDraftsOverride();
    d.len = @min(d.len, @max(want, floor_d));
}

fn trim(d: *dsv41.DsparkDraft, f: *const abi.Forward, mdl: *const dsv41.Dsv41Model) void {
    d.len = @min(d.len, f.accept_cap, dsv41.maxVerifyDrafts(mdl), abi.max_round_tokens - 1);
    const stops = f.stop_ids.slice();
    for (d.ids[1 .. d.len + 1], 0..) |id, k| if (std.mem.indexOfScalar(u32, stops, id) != null) {
        d.len = k;
        break;
    };
}

/// A round of `verified` drafts that kept `accepted`, its `tokens` committed: the slot's policy learns from it (a stage
/// round), counts a plain tick (a skipped one), or nothing (a copy, as PR 1256's copy step).
fn learned(lane: *Lane, kind: Kind, conf: []const f32, verified: usize, accepted: usize, tokens: usize, next_hit: ?bool) void {
    switch (kind) {
        .staged => {
            lane.policy.learn(conf, verified, accepted, next_hit);
            lane.policy.roundDone(1, verified + 1, tokens, 0);
        },
        .skipped => lane.policy.plainDone(1, 1),
        .copy => {},
    }
}

/// A greedy round that kept every verified draft of `drafted` knows the first one it did not verify: the trunk's
/// `next_token` stands where it would. Null when there is none, or the round was sampled (its next token is a draw).
fn nextDecides(d: *const dsv41.DsparkDraft, drafted: usize, accepted: usize, next_token: u32, stochastic: bool) ?bool {
    if (stochastic or accepted != d.len or d.len >= drafted or d.len + 1 >= d.ids.len) return null;
    return d.ids[d.len + 1] == next_token;
}

fn write(out: *abi.ForwardOut, r: *const dsv41.DsparkRound, rows: usize, position: usize) void {
    const n: usize = @min(r.tokens.len, abi.max_round_tokens);
    out.round.n = @intCast(n);
    out.round.accepted = r.accepted;
    out.round.next_token = r.next_token;
    out.round.rows = @intCast(rows);
    out.round.position = position;
    @memcpy(out.round.tokens[0..n], r.tokens[0..n]);
}

/// A greedy round: draft (or take the engine's copy), verify `[t1, drafts]`, keep the longest prefix the trunk's
/// masked argmax agrees with, the trunk's token after it pending.
fn step(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const e = switch (enter(mp, f, out, true)) {
        .ok => |x| x,
        .no => |v| return v,
    };
    defer e.deinit();
    var p = plan(e, f, false) catch |err| return failed(err);
    defer p.deinit();
    var r = dsv41.dsparkRoundWith(e.mdl, gpa, e.st, e.t1, &p.d, f.accept_cap) catch |err| return failed(err);
    defer r.deinit(gpa);
    if (pp.on()) pp.endRound(p.d.len, r.accepted, e.mdl.s);
    write(out, &r, p.d.len + 1, e.st.n);
    const conf = p.d.confidence[0..@min(p.drafted, p.d.confidence.len)];
    learned(e.lane, p.kind, conf, p.d.len, r.accepted, r.tokens.len, nextDecides(&p.d, p.drafted, r.accepted, r.next_token, false));
    return .ok;
}

/// The first half of a sampled round: the drafts (drawn from the drafts' own law at `draft_temperature` when the
/// switch serves, else argmax or the engine's copy) and the verify's logits `[rows, vocab]` f32; the verify stays open.
fn verify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const e = switch (enter(mp, f, out, false)) {
        .ok => |x| x,
        .no => |v| return v,
    };
    defer e.deinit();
    const sample = f.draft_temperature > 0 and dsv41.draftSampleServes(e.mdl);
    var p = plan(e, f, sample) catch |err| return failed(err);
    defer p.deinit();
    var pend = dsv41.dsparkBeginWith(e.mdl, gpa, e.st, e.t1, &p.d) catch |err| return failed(err);
    var logits = mlx.mlx_array_new();
    mlx.check(mlx.mlx_astype(&logits, pend.vl_g, .float32, e.mdl.s)) catch |err| {
        _ = mlx.mlx_array_free(logits);
        if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &pend, 0, 0)) |r| {
            var kept = r;
            kept.deinit(gpa);
        } else |_| {}
        pend.deinit();
        return failed(err);
    };
    const rows = pend.b + 1;
    var dp_opt: mlx.mlx_array = .{ .ctx = null };
    if (p.q.ctx != null and pend.b > 0) {
        dp_opt = rowsOf(p.q, 0, pend.b, e.mdl.s) catch |err| {
            _ = mlx.mlx_array_free(logits);
            if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &pend, 0, 0)) |r| {
                var kept = r;
                kept.deinit(gpa);
            } else |_| {}
            pend.deinit();
            return failed(err);
        };
    }
    if (kit.zeroMlxEnabled()) {
        // Single batched GPU sync for both logits and draft_probs (eliminates back-to-back blocking evals).
        const eval_arrs = [_]mlx.mlx_array{ logits, dp_opt };
        kit.nativeEvalBatch(if (dp_opt.ctx != null) eval_arrs[0..2] else eval_arrs[0..1]) catch |err| {
            _ = mlx.mlx_array_free(logits);
            if (dp_opt.ctx != null) _ = mlx.mlx_array_free(dp_opt);
            if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &pend, 0, 0)) |r| {
                var kept = r;
                kept.deinit(gpa);
            } else |_| {}
            pend.deinit();
            return failed(err);
        };
        const host_logits = kit.nativeArrayToHost(logits) catch |err| {
            _ = mlx.mlx_array_free(logits);
            if (dp_opt.ctx != null) _ = mlx.mlx_array_free(dp_opt);
            if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &pend, 0, 0)) |r| {
                var kept = r;
                kept.deinit(gpa);
            } else |_| {}
            pend.deinit();
            return failed(err);
        };
        _ = mlx.mlx_array_free(logits);
        out.logits = .{ .ctx = host_logits.ctx };
        if (dp_opt.ctx != null) {
            const host_dp = kit.nativeArrayToHost(dp_opt) catch |err| {
                _ = mlx.mlx_array_free(dp_opt);
                kit.freeEdgeArray(.{ .ctx = out.logits.ctx });
                out.logits = .{};
                if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &pend, 0, 0)) |r| {
                    var kept = r;
                    kept.deinit(gpa);
                } else |_| {}
                pend.deinit();
                return failed(err);
            };
            _ = mlx.mlx_array_free(dp_opt);
            out.draft_probs = .{ .ctx = host_dp.ctx };
        }
    } else {
        out.logits = .{ .ctx = logits.ctx };
        if (dp_opt.ctx != null) out.draft_probs = .{ .ctx = dp_opt.ctx };
    }
    out.round.n = @intCast(rows);
    out.round.rows = @intCast(rows);
    @memcpy(out.round.tokens[0..rows], pend.verify[0..rows]);
    const open_slot: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    const open_gen: u64 = e.mdl.state_gen;
    var o: Open = .{ .p = pend, .key = keyOf(mp, open_slot), .gen = open_gen, .kind = p.kind, .drafted = @min(p.drafted, policy2.MAX_DRAFTS) };
    const conf = p.d.confidence[0..@min(o.drafted, p.d.confidence.len)];
    @memcpy(o.conf[0..conf.len], conf);
    o.drafted = conf.len;
    open = o;
    return .ok;
}

/// The second half: keep `t1` and the first `accepted` drafts of the open verify.
fn finish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const mdl = runner.moduleOf(mp);
    var o = open orelse return refuse("no verify is open");
    if (o.key.m != @intFromPtr(mp)) return refuse("no verify is open for this model");
    open = null;
    defer o.p.deinit();
    const st: *dsv41.State = if (o.key.slot != 0) blk: {
        const live = runner.slotState(mp, o.key.slot) orelse return refuse("the open verify's state is gone");
        if (live.gen != o.gen or live.st.verify == null) return refuse("the open verify's state changed");
        break :blk live.st;
    } else blk: {
        const s = if (mdl.dec_state) |*ds| ds else return refuse("the open verify's state is gone");
        if (mdl.state_gen != o.gen or s.verify == null) return refuse("the open verify's state changed");
        break :blk s;
    };
    if (accepted > o.p.b) {
        if (dsv41.dsparkFinish(mdl, gpa, st, &o.p, 0, 0)) |r| {
            var kept = r;
            kept.deinit(gpa);
        } else |_| {}
        return refuse("more drafts accepted than verified");
    }
    var r = dsv41.dsparkFinish(mdl, gpa, st, &o.p, accepted, 0) catch |err| return failed(err);
    defer r.deinit(gpa);
    if (pp.on()) pp.endRound(o.p.b, accepted, mdl.s);
    write(out, &r, o.p.b + 1, st.n);
    if (lanes.getPtr(o.key)) |l| learned(l, o.kind, o.conf[0..o.drafted], o.p.b, accepted, r.tokens.len, null);
    return .ok;
}

/// A sampled draft (the in-tree path's `draftSampled`): the block's uniforms from a fresh key of the round's seed, its
/// tokens drawn from softmax(row / T) of the Markov-biased rows, and their law `q`.
fn sampled(e: Entry, temperature: f32, seed: u64) !dsv41.SampledDraft {
    const s = e.mdl.s;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    const lo = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, &[_]c_int{ @intCast(e.mdl.ds_block), @intCast(e.mdl.vocab) }, 2, .float32, key, s));
    return dsv41.dsparkDraftSampled(e.mdl, gpa, e.st, e.t1, u, 1 / @max(temperature, 1e-5));
}

/// Rows `[lo, lo + n)` of `a` `[R, V]` (a new reference).
fn rowsOf(a: mlx.mlx_array, lo: usize, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, a, &[_]c_int{ @intCast(lo), 0 }, 2, &[_]c_int{ @intCast(lo + n), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return o;
}

// ── group rounds ──

/// Whether the module runs several slots' rounds as one batch: its stages loaded, its states batched (no pair, no
/// streamed bank), not exact's whole-row path (exact covers one request at a time) and not exact solo (every request
/// alone, `config.exactSolo`).
fn groups(mdl: *const dsv41.Dsv41Model) bool {
    return mdl.dspark != null and mdl.pair == null and mdl.streamed == null and !dsv41.exactServes(mdl) and !config.exactSolo();
}

fn groupWidth(mp: *anyopaque) callconv(.c) u32 {
    return if (groups(runner.moduleOf(mp))) @intCast(max_group) else 1;
}

/// `verify` for `n` slots at once, one forward: each slot's draft is the engine's copy, the stages' (every staging
/// slot's block in one pass, cut by its policy) or `t1` alone; one batched verify; each slot's rows' logits
/// `[rows_k, vocab]` f32 and ids into `outs[k]`. A group draws no law: a sampled slot's drafts are point masses.
fn verifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const count: usize = n;
    if (count == 0 or count > max_group) return refuse("a group round carries 1 to 16 slots");
    const mdl = runner.moduleOf(mp);
    if (!groups(mdl)) return Verdict.refuse(.unsupported, "ds41_hint8: this load runs no group rounds (a pair, a streamed bank or exact)");
    closeStale(mp, mdl);
    var slots: [max_group]u32 = undefined;
    for (fs[0..count], outs[0..count], slots[0..count]) |*f, *o, *slot| {
        if (o.size < @sizeOf(abi.ForwardOut)) return refuse("the host's ForwardOut has no round");
        if (f.tokens.len != 1 or f.slots.len != 1) return refuse("a group lane is one slot's committed token");
        slot.* = f.slots.slice()[0];
    }
    var states: [max_group]*dsv41.State = undefined;
    var gens: [max_group]u64 = undefined;
    if (!runner.slotStates(mp, slots[0..count], states[0..count], gens[0..count])) return Verdict.refuse(.unsupported, "ds41_hint8: a group slot has no state");
    for (fs[0..count], states[0..count]) |*f, st| if (f.positions.len > 0 and st.n != f.positions.slice()[0]) return refuse("the position does not follow the slot's state");
    lanes.ensureUnusedCapacity(gpa, n) catch return refuse("out of memory");
    var ls: [max_group]*Lane = undefined;
    for (slots[0..count], ls[0..count]) |slot, *l| {
        const gop = lanes.getOrPutAssumeCapacity(keyOf(mp, slot));
        if (!gop.found_existing) gop.value_ptr.* = .{};
        l.* = gop.value_ptr;
    }
    mdl.ds_want_conf = true;

    // Drafts: the engine's copy where it sent one, else the stages for every slot the policy drafts, in one pass.
    var drafts: [max_group]dsv41.DsparkDraft = undefined;
    var kinds: [max_group]Kind = undefined;
    var drafted: [max_group]usize = @splat(0);
    var made: usize = 0;
    defer for (drafts[0..made]) |*d| d.deinit(gpa);
    var staged: [max_group]usize = undefined;
    var n_stage: usize = 0;
    for (fs[0..count], ls[0..count], 0..) |*f, l, k| {
        const t1 = f.tokens.slice()[0];
        l.rounds = true;
        // A group with no row to spare verifies no stage draft: it drafts none.
        if (f.draft_ids.len > 0) {
            drafts[k] = copied(t1, f.draft_ids.slice()) catch |err| return failed(err);
            kinds[k] = .copy;
        } else if (f.accept_cap > 0 and (dsv41.batchZeroMlxOn() or count < max_group) and l.policy.drafting.shouldDraft()) {
            drafts[k] = alone(t1) catch |err| return failed(err);
            kinds[k] = .staged;
            staged[n_stage] = k;
            n_stage += 1;
            // The request's draft vocabulary mode before its first stage draft (a sampled request drafts every id);
            // the batched draft reads no prompt ids, so a later solo round adds them (`draftPromptVocab`).
            if (!l.moded) {
                dsv41.draftVocabMode(mdl, states[k], f.draft_temperature == 0);
                l.moded = true;
            }
        } else {
            drafts[k] = alone(t1) catch |err| return failed(err);
            kinds[k] = .skipped;
        }
        made += 1;
    }
    if (n_stage > 0) {
        var sts: [max_group]*dsv41.State = undefined;
        var sgens: [max_group]u64 = undefined;
        var t1s: [max_group]u32 = undefined;
        for (staged[0..n_stage], 0..) |k, i| {
            sts[i] = states[k];
            sgens[i] = gens[k];
            t1s[i] = drafts[k].ids[0];
        }
        var blocks: [max_group]dsv41.DsparkDraft = undefined;
        dsv41.dsparkDraftBatched(mdl, gpa, sts[0..n_stage], sgens[0..n_stage], t1s[0..n_stage], false, blocks[0..n_stage]) catch |err| return failed(err);
        for (staged[0..n_stage], blocks[0..n_stage]) |k, b| {
            drafts[k].deinit(gpa);
            drafts[k] = b;
        }
    }
    var chunks: [max_group][]const u32 = undefined;
    var rows: usize = 0;
    for (fs[0..count], ls[0..count], 0..) |*f, l, k| {
        if (kinds[k] == .staged) {
            drafted[k] = drafts[k].len;
            cut(&drafts[k], &l.policy);
        }
        trim(&drafts[k], f, mdl);
        chunks[k] = drafts[k].ids[0 .. drafts[k].len + 1];
        rows += chunks[k].len;
    }

    // One verify: a round that verifies no draft is the group's plain step, with nothing to roll back.
    const any_draft = rows > count;
    const logits = dsv41.extendBatched(mdl, gpa, states[0..count], gens[0..count], chunks[0..count], any_draft) catch |err| return failed(err);
    defer _ = mlx.mlx_array_free(logits);
    var g: Group = .{ .mp = @intFromPtr(mp), .n = count, .slots = undefined, .gens = undefined, .closed = @splat(false), .drafted = any_draft, .lanes = undefined };
    @memcpy(g.slots[0..count], slots[0..count]);
    @memcpy(g.gens[0..count], gens[0..count]);
    for (g.lanes[0..count], drafts[0..count], kinds[0..count], drafted[0..count]) |*gl, d, kind, made_k| {
        gl.* = .{ .kind = kind, .verified = d.len, .drafted = 0, .conf = @splat(0) };
        const conf = d.confidence[0..@min(made_k, d.confidence.len, policy2.MAX_DRAFTS)];
        @memcpy(gl.conf[0..conf.len], conf);
        gl.drafted = conf.len;
    }
    // Open from here: a failure below leaves it to the next round's `closeStale`.
    group = g;
    // Under Zero-MLX, evaluate `logits` ONCE before slicing `0..count` (1 GPU sync instead of up to 16).
    if (kit.zeroMlxEnabled()) {
        kit.nativeEvalBatch(&.{logits}) catch |err| return failed(err);
    }
    var off: usize = 0;
    var done: usize = 0;
    for (chunks[0..count], outs[0..count]) |ch, *o| {
        const lg = rowsOf(logits, off, ch.len, mdl.s) catch |err| {
            for (outs[0..done]) |*x| {
                if (kit.zeroMlxEnabled()) kit.freeEdgeArray(.{ .ctx = x.logits.ctx }) else _ = mlx.mlx_array_free(.{ .ctx = x.logits.ctx });
                x.logits = .{};
            }
            return failed(err);
        };
        if (kit.zeroMlxEnabled()) {
            const host_lg = kit.nativeArrayToHost(lg) catch |err| {
                _ = mlx.mlx_array_free(lg);
                for (outs[0..done]) |*x| {
                    kit.freeEdgeArray(.{ .ctx = x.logits.ctx });
                    x.logits = .{};
                }
                return failed(err);
            };
            _ = mlx.mlx_array_free(lg);
            o.logits = .{ .ctx = host_lg.ctx };
        } else o.logits = .{ .ctx = lg.ctx };
        o.round.n = @intCast(ch.len);
        o.round.rows = @intCast(ch.len);
        o.round.accepted = 0;
        @memcpy(o.round.tokens[0..ch.len], ch);
        off += ch.len;
        done += 1;
    }
    return .ok;
}

/// `finish` for the open group: slot `slots[k]` keeps `t1` and its first `accepted[k]` drafts, in the order the verify
/// took them; `outs[k].round.position` is its state's position after.
fn finishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const mdl = runner.moduleOf(mp);
    const g = group orelse return refuse("no group verify is open");
    var fits = g.mp == @intFromPtr(mp) and n == g.n;
    if (fits) for (slots[0..g.n], accepted[0..g.n], g.slots[0..g.n], g.lanes[0..g.n], g.closed[0..g.n]) |s, a, gs, gl, cl| {
        fits = fits and !cl and s == gs and a <= gl.verified and (g.drafted or a == 0);
    };
    if (!fits) {
        closeStale(mp, mdl);
        return refuse("the group finish does not match its verify");
    }
    var states: [max_group]*dsv41.State = undefined;
    var gens: [max_group]u64 = undefined;
    var all_live = true;
    for (g.slots[0..g.n], g.gens[0..g.n], states[0..g.n], gens[0..g.n]) |slot, want_gen, *st_out, *gen_out| {
        const live = runner.slotState(mp, slot) orelse {
            all_live = false;
            break;
        };
        if (live.gen != want_gen or (g.drafted and live.st.verify == null)) {
            all_live = false;
            break;
        }
        st_out.* = live.st;
        gen_out.* = live.gen;
    }
    if (!all_live) {
        closeStale(mp, mdl);
        return refuse("a group slot's state is gone");
    }
    group = null;
    if (g.drafted and dsv41.batchZeroMlxOn() and g.n >= 2) {
        var keeps: [max_group]usize = undefined;
        for (accepted[0..g.n], keeps[0..g.n]) |a, *kn| kn.* = a + 1;
        dsv41.finishVerifyGroup(mdl, gpa, states[0..g.n], keeps[0..g.n]) catch |err| return failed(err);
        for (states[0..g.n], accepted[0..g.n], outs[0..g.n], g.slots[0..g.n], g.lanes[0..g.n]) |st, a, *o, slot, gl| {
            o.round.position = st.n;
            o.round.accepted = a;
            if (lanes.getPtr(keyOf(mp, slot))) |l| learned(l, gl.kind, gl.conf[0..gl.drafted], gl.verified, a, a + 1, null);
        }
        return .ok;
    }
    for (states[0..g.n], accepted[0..g.n], outs[0..g.n], g.slots[0..g.n], g.lanes[0..g.n]) |st, a, *o, slot, gl| {
        if (g.drafted) dsv41.finishVerify(mdl, gpa, st, a + 1) catch |err| return failed(err);
        o.round.position = st.n;
        o.round.accepted = a;
        if (lanes.getPtr(keyOf(mp, slot))) |l| learned(l, gl.kind, gl.conf[0..gl.drafted], gl.verified, a, a + 1, null);
    }
    return .ok;
}

/// `NativeDrafter.default_typical`: `DS41_HINT8_PRECISION=lossy`'s typical pair (`levers.lossyTypical`), which the
/// engine applies to a sampled request whose acceptance the request, the model's settings and the launch left unset.
fn defaultTypical(_: *anyopaque, delta: *f32, eps: *f32) callconv(.c) bool {
    const t = runner.lossyTypical() orelse return false;
    delta.* = t.delta;
    eps.* = t.eps;
    return true;
}

// ── tests ──

const testing = std.testing;

test "ds41_hint8 drafter: a greedy round that kept every verified draft learns the first unverified one from its next token" {
    var ids = [_]u32{ 10, 11, 12, 13, 14, 15 };
    var conf = [_]f32{ 1, 1, 1, 1, 1 };
    var d: dsv41.DsparkDraft = .{ .ids = &ids, .len = 2, .logits = &.{}, .confidence = &conf };
    // Drafts 0 and 1 (ids 11, 12) kept: the trunk's next token is draft 2 (id 13), a hit; any other id, a miss.
    try testing.expectEqual(@as(?bool, true), nextDecides(&d, 5, 2, 13, false));
    try testing.expectEqual(@as(?bool, false), nextDecides(&d, 5, 2, 99, false));
    // A reject among the verified drafts, a sampled round, or no draft past the verified ones: nothing to learn.
    try testing.expectEqual(@as(?bool, null), nextDecides(&d, 5, 1, 12, false));
    try testing.expectEqual(@as(?bool, null), nextDecides(&d, 5, 2, 13, true));
    try testing.expectEqual(@as(?bool, null), nextDecides(&d, 2, 2, 13, false));
    // A round that verified t1 alone learns draft 0 (id 11).
    d.len = 0;
    try testing.expectEqual(@as(?bool, true), nextDecides(&d, 5, 0, 11, false));
}

test "ds41_hint8 drafter: the policy cuts a sure block wide and an unsure one to t1 alone, and a prompt is kept once a slot until released" {
    var sure: policy2.Policy = .{ .modeled = true };
    var ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var hi = [_]f32{ 9, 9, 9, 9, 9 };
    var d: dsv41.DsparkDraft = .{ .ids = &ids, .len = 5, .logits = &.{}, .confidence = &hi };
    cut(&d, &sure);
    try testing.expect(d.len >= 3);
    var lo = [_]f32{ -9, -9, -9, -9, -9 };
    d = .{ .ids = &ids, .len = 5, .logits = &.{}, .confidence = &lo };
    cut(&d, &sure);
    try testing.expectEqual(@as(usize, 0), d.len);
    var fake: u8 = 0;
    const mp: *anyopaque = &fake;
    notePrompt(mp, 7, &.{ 4, 8, 15 });
    notePrompt(mp, 7, &.{ 16, 23 });
    try testing.expectEqualSlices(u32, &.{ 4, 8, 15 }, lanes.getPtr(keyOf(mp, 7)).?.prompt);
    dropLane(mp, 7);
    try testing.expect(lanes.getPtr(keyOf(mp, 7)) == null);
    notePrompt(mp, 8, &.{ 1, 2 });
    notePrompt(mp, 9, &.{ 3, 4 });
    dropLanesForModel(mp);
    try testing.expect(lanes.getPtr(keyOf(mp, 8)) == null);
    try testing.expect(lanes.getPtr(keyOf(mp, 9)) == null);
}
